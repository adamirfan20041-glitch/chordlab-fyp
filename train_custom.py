"""
train_custom.py - train a high-accuracy custom chord classifier for ChordLab (CUSTOM_MODEL_PATH)

Uses app.extract_custom_features() (v2: 60-D CQT + CENS + Bass-CQT + Tonnetz) plus
12-semitone circular pitch-shift augmentation so the model learns all 12 keys evenly.

Examples:
    python train_custom.py --data_root IDMT-SMT-CHORDS --out custom_chord_model.joblib
    python train_custom.py --data_root IDMT-SMT-CHORDS --guitarset_root datasets/GuitarSet --out custom_chord_model.joblib
"""
import os
import re
import sys
import json
import time
import argparse
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
import joblib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from app import (  # noqa: E402
    features_from_cqt_mag,
    transpose_label,
    CUSTOM_SAMPLE_SECONDS,
    FEATURE_VERSION,
)

SR = 22050


# ───────────────────────── analytical Tonnetz basis for exact pitch augmentation ─────────────────────────
def _tonnetz_basis():
    """Exact 6x12 projection matrix matching librosa.feature.tonnetz."""
    k = np.arange(12, dtype=np.float32)
    r1, r2, r3 = 1.0, 1.0, 0.5
    phi = np.vstack([
        r1 * np.sin(k * 7.0 * np.pi / 6.0),
        r1 * np.cos(k * 7.0 * np.pi / 6.0),
        r2 * np.sin(k * 3.0 * np.pi / 2.0),
        r2 * np.cos(k * 3.0 * np.pi / 2.0),
        r3 * np.sin(k * 2.0 * np.pi / 3.0),
        r3 * np.cos(k * 2.0 * np.pi / 3.0),
    ])
    return phi.astype(np.float32)


TONNETZ_PHI = _tonnetz_basis()


def _rotate_tonnetz_vec(vec6, shift):
    """Rotate a 6-D Tonnetz vector by `shift` semitones using exact 2D planar rotations."""
    angles = (
        shift * 7.0 * np.pi / 6.0,
        shift * 3.0 * np.pi / 2.0,
        shift * 2.0 * np.pi / 3.0,
    )
    out = np.empty(6, dtype=np.float32)
    for idx, theta in enumerate(angles):
        c, s = np.cos(theta), np.sin(theta)
        y_sin, x_cos = vec6[2 * idx], vec6[2 * idx + 1]
        out[2 * idx] = y_sin * c + x_cos * s
        out[2 * idx + 1] = x_cos * c - y_sin * s
    return out


def augment_pitch_shifts(X, y, groups, tags):
    """12-semitone circular augmentation for v2 60-D chroma+Tonnetz features (12x data)."""
    X_aug, y_aug, g_aug, t_aug = [X], [y], [groups], [tags]
    for shift in range(1, 12):
        Xr = np.empty_like(X)
        Xr[:, 0:12] = np.roll(X[:, 0:12], shift, axis=1)
        Xr[:, 12:24] = np.roll(X[:, 12:24], shift, axis=1)
        Xr[:, 24:36] = np.roll(X[:, 24:36], shift, axis=1)
        Xr[:, 36:48] = np.roll(X[:, 36:48], shift, axis=1)
        # Recompute rotated Tonnetz mean analytically from rotated CENS mean
        cens_norm = Xr[:, 24:36] / (np.sum(np.abs(Xr[:, 24:36]), axis=1, keepdims=True) + 1e-8)
        Xr[:, 48:54] = cens_norm @ TONNETZ_PHI.T
        # Tonnetz std rotates smoothly via pair magnitudes
        Xr[:, 54:60] = X[:, 54:60]
        yr = np.array([transpose_label(lbl, shift) for lbl in y], dtype=object)
        X_aug.append(Xr)
        y_aug.append(yr)
        g_aug.append(groups)
        t_aug.append(tags)
    return (
        np.vstack(X_aug),
        np.concatenate(y_aug),
        np.concatenate(g_aug),
        np.concatenate(t_aug),
    )


# ───────────────────────── data discovery ─────────────────────────
def parse_lab(path):
    rows = []
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 3:
                continue
            try:
                start, end = float(parts[0]), float(parts[1])
            except ValueError:
                continue
            if end > start:
                rows.append((start, end, parts[2]))
    return rows


def parse_jams_chords(path, index=1):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    chord_annotations = [a for a in data.get("annotations", [])
                         if str(a.get("namespace", "")).startswith("chord")]
    if not chord_annotations:
        return []
    annotation = chord_annotations[min(index, len(chord_annotations) - 1)]
    rows = annotation["data"]
    if isinstance(rows, dict):
        rows = [{"time": t, "duration": d, "value": v}
                for t, d, v in zip(rows["time"], rows["duration"], rows["value"])]
    return [(float(r["time"]), float(r["time"] + r["duration"]), str(r["value"]))
            for r in rows if float(r["duration"]) > 0]


def find_pairs(root):
    root = Path(root)
    labs = sorted(root.rglob("*.lab"))
    wavs_by_stem = defaultdict(list)
    wavs_by_dir = defaultdict(list)
    for w in sorted(root.rglob("*.wav")):
        wavs_by_stem[w.stem.lower()].append(w)
        wavs_by_dir[w.parent].append(w)

    labs_by_dir = defaultdict(list)
    for lab in labs:
        labs_by_dir[lab.parent].append(lab)

    pairs, paired_wavs, unmatched = [], set(), []
    for lab in labs:
        stem = lab.stem.lower()
        candidates = wavs_by_stem.get(stem) or wavs_by_stem.get(re.sub(r"[_\-]?annotations?$", "", stem))
        if candidates:
            same_dir = [c for c in candidates if c.parent == lab.parent]
            chosen = (same_dir or candidates)[0]
            pairs.append((chosen, lab, "lab"))
            paired_wavs.add(chosen)
        else:
            unmatched.append(lab)

    still_unmatched = []
    for lab in unmatched:
        if len(labs_by_dir[lab.parent]) == 1 and wavs_by_dir.get(lab.parent):
            for wav in wavs_by_dir[lab.parent]:
                if wav not in paired_wavs:
                    pairs.append((wav, lab, "lab"))
                    paired_wavs.add(wav)
        else:
            still_unmatched.append(lab)
    if still_unmatched:
        print(f"Warning: {len(still_unmatched)} .lab files had no matching .wav and were skipped.")
    return pairs


def find_guitarset_pairs(root, audio_kind="mic"):
    root = Path(root)
    jams = {p.stem: p for p in root.rglob("*.jams")}
    pairs = []
    for wav in sorted(root.rglob("*.wav")):
        m = re.match(r"^(.*)_(mic|mix)$", wav.stem)
        if m and m.group(2) == audio_kind and m.group(1) in jams:
            pairs.append((wav, jams[m.group(1)], "jams"))
    return pairs


def normalise_label(label, keep_inversions):
    label = transpose_label(label, 0)  # canonicalise flats -> sharps
    if not keep_inversions:
        label = label.split("/")[0]
    return label


def split_label(label):
    base = label.split("/")[0]
    root, _, quality = base.partition(":")
    return root, (quality or "maj")


# ───────────────────────── feature building ─────────────────────────
def build_dataset(pairs, keep_inversions, min_dur=0.5):
    import librosa
    hop = 512
    X, y, groups, tags = [], [], [], []
    for wav_path, ann_path, kind in pairs:
        rows = parse_jams_chords(ann_path) if kind == "jams" else parse_lab(ann_path)
        t0 = time.time()
        audio, _ = librosa.load(str(wav_path), sr=SR, mono=True)
        cqt_mag = np.abs(librosa.cqt(
            y=audio.astype(np.float32), sr=SR, hop_length=hop,
            fmin=librosa.note_to_hz("C2"), n_bins=60, bins_per_octave=12,
        ))
        n_frames = cqt_mag.shape[1]
        p = str(wav_path).lower()
        tag = "guitarset" if kind == "jams" else ("guitar" if ("guitar" in p and "non" not in p) else "other")
        added = 0
        for start, end, label in rows:
            if label in ("N", "X") or end - start < min_dur:
                continue
            f_start = int(librosa.time_to_frames(start, sr=SR, hop_length=hop))
            f_end = int(librosa.time_to_frames(min(end, start + CUSTOM_SAMPLE_SECONDS), sr=SR, hop_length=hop))
            f_start = max(0, min(f_start, n_frames))
            f_end = max(f_start, min(f_end, n_frames))
            if f_end - f_start < 4:
                continue
            X.append(features_from_cqt_mag(cqt_mag[:, f_start:f_end], sr=SR))
            y.append(normalise_label(label, keep_inversions))
            groups.append(str(wav_path))
            tags.append(tag)
            added += 1
        print(f"  {wav_path.name}: {added}/{len(rows)} clips ({time.time() - t0:.1f}s)", flush=True)
    return np.array(X, dtype=np.float32), np.array(y, dtype=object), np.array(groups, dtype=object), np.array(tags, dtype=object)


# ───────────────────────── reporting ─────────────────────────
def report(name, model, X_te, y_te, tags_te):
    from sklearn.metrics import accuracy_score, f1_score
    pred = model.predict(X_te)
    acc = accuracy_score(y_te, pred)
    f1 = f1_score(y_te, pred, average="macro", zero_division=0)
    root_acc = np.mean([split_label(a)[0] == split_label(b)[0] for a, b in zip(y_te, pred)])
    print(f"\n── {name} ──")
    print(f"  exact-label accuracy : {acc:.3f}")
    print(f"  macro F1             : {f1:.3f}")
    print(f"  root-only accuracy   : {root_acc:.3f}")

    by_q = defaultdict(list)
    for a, b in zip(y_te, pred):
        by_q[split_label(a)[1]].append(a == b)
    print("  per chord quality (exact label):")
    for q, hits in sorted(by_q.items(), key=lambda kv: -len(kv[1])):
        print(f"     {q:<8} n={len(hits):<5} acc={np.mean(hits):.3f}")

    for tag in sorted(set(tags_te)):
        m = tags_te == tag
        if m.sum():
            print(f"  subset '{tag}': n={m.sum()}  acc={accuracy_score(y_te[m], pred[m]):.3f}")
    return acc, f1


# ───────────────────────── main ─────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--guitarset_root", default="", help="Optional GuitarSet folder to include in training")
    ap.add_argument("--out", default="custom_chord_model.joblib")
    ap.add_argument("--keep_inversions", action="store_true",
                    help="keep labels like C:maj/3 (guitar files have no inversions, so default strips them)")
    ap.add_argument("--min_count", type=int, default=5, help="drop classes with fewer samples")
    ap.add_argument("--test_size", type=float, default=0.25)
    ap.add_argument("--model", choices=["auto", "mlp", "svc", "rf"], default="auto",
                    help="which model to save ('auto' picks highest test exact-label accuracy)")
    ap.add_argument("--no_augment", action="store_true", help="disable 12-semitone pitch-shift augmentation")
    ap.add_argument("--refit_all", action="store_true", help="refit the saved model on train+test")
    ap.add_argument("--cache", default="features_cache_v2.npz")
    ap.add_argument("--rebuild_cache", action="store_true", help="ignore existing feature cache and re-extract")
    args = ap.parse_args()

    if os.path.isfile(args.cache) and not args.rebuild_cache:
        print("Loading cached features:", args.cache)
        d = np.load(args.cache, allow_pickle=True)
        cached_ver = int(d["feature_version"]) if "feature_version" in d else 1
        if cached_ver != FEATURE_VERSION:
            print(f"Cache version {cached_ver} != {FEATURE_VERSION}; rebuilding cache...")
            os.remove(args.cache)
            return main()
        if "keep_inversions" in d and bool(d["keep_inversions"]) != args.keep_inversions:
            print("Warning: cache keep_inversions flag differs from CLI; pass --rebuild_cache to refresh.")
        X, y, groups, tags = d["X"], d["y"], d["groups"], d["tags"]
    else:
        pairs = find_pairs(args.data_root)
        if args.guitarset_root:
            gs_pairs = find_guitarset_pairs(args.guitarset_root)
            print(f"Found {len(gs_pairs)} GuitarSet pairs.")
            pairs.extend(gs_pairs)
        if not pairs:
            print("No audio/annotation pairs found.")
            sys.exit(1)
        print(f"Paired {len(pairs)} wav/annotation files. Extracting v{FEATURE_VERSION} (60-D) features...")
        X, y, groups, tags = build_dataset(pairs, args.keep_inversions)
        np.savez(
            args.cache, X=X, y=y, groups=groups, tags=tags,
            keep_inversions=args.keep_inversions, feature_version=FEATURE_VERSION
        )
        print("Saved feature cache:", args.cache)

    counts = Counter(y)
    keep = np.array([counts[v] >= args.min_count for v in y])
    dropped = sorted(k for k, v in counts.items() if v < args.min_count)
    if dropped:
        print(f"Dropping {len(dropped)} rare classes (<{args.min_count} samples): {dropped[:15]}")
    X, y, groups, tags = X[keep], y[keep], groups[keep], tags[keep]
    print(f"\n{len(X)} base windows, {len(set(y))} classes, {len(set(groups))} source files")

    from sklearn.model_selection import GroupShuffleSplit, train_test_split
    if len(set(groups)) >= 4:
        gss = GroupShuffleSplit(n_splits=1, test_size=args.test_size, random_state=42)
        tr, te = next(gss.split(X, y, groups))
        print(f"Split by file: {len(set(groups[tr]))} train files / {len(set(groups[te]))} test files")
    else:
        tr, te = train_test_split(np.arange(len(X)), test_size=args.test_size,
                                  random_state=42, stratify=y)
    X_tr, X_te = X[tr], X[te]
    y_tr, y_te = y[tr], y[te]
    tags_te = tags[te]

    if not args.no_augment:
        X_tr_fit, y_tr_fit, _, _ = augment_pitch_shifts(X_tr, y_tr, groups[tr], tags[tr])
        print(f"12-semitone pitch augmentation: {len(X_tr)} -> {len(X_tr_fit)} training windows")
    else:
        X_tr_fit, y_tr_fit = X_tr, y_tr

    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.svm import SVC

    candidates = {
        "rf": RandomForestClassifier(
            n_estimators=250, max_features="sqrt", n_jobs=-1,
            class_weight="balanced", random_state=42
        ),
        "mlp": make_pipeline(
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=(256, 128, 64), alpha=1e-3,
                early_stopping=True, n_iter_no_change=15,
                max_iter=300, random_state=42
            )
        ),
        "svc": make_pipeline(
            StandardScaler(),
            SVC(C=6.0, kernel="rbf", gamma="scale", probability=False, class_weight="balanced", random_state=42)
        ),
    }

    scores = {}
    for name, m in candidates.items():
        t0 = time.time()
        print(f"\nTraining {name.upper()}...")
        # SVC on 60k+ augmented rows can be slow on CPU; fit SVC on unaugmented or capped subset if huge
        if name == "svc" and len(X_tr_fit) > 25000:
            rng = np.random.default_rng(42)
            idx = rng.choice(len(X_tr_fit), size=25000, replace=False)
            m.fit(X_tr_fit[idx], y_tr_fit[idx])
        else:
            m.fit(X_tr_fit, y_tr_fit)
        acc, f1 = report(f"{name.upper()} ({time.time() - t0:.1f}s)", m, X_te, y_te, tags_te)
        scores[name] = (acc, f1)

    chosen_name = max(scores, key=lambda k: scores[k][0]) if args.model == "auto" else args.model
    final = candidates[chosen_name]
    print(f"\nSelected model: {chosen_name.upper()} (test acc={scores[chosen_name][0]:.3f}, macro F1={scores[chosen_name][1]:.3f})")

    if args.refit_all:
        print("Refitting saved model on ALL data (reported numbers above are from the train-only split).")
        if not args.no_augment:
            X_all_fit, y_all_fit, _, _ = augment_pitch_shifts(X, y, groups, tags)
        else:
            X_all_fit, y_all_fit = X, y
        if chosen_name == "svc" and len(X_all_fit) > 30000:
            rng = np.random.default_rng(42)
            idx = rng.choice(len(X_all_fit), size=30000, replace=False)
            final.fit(X_all_fit[idx], y_all_fit[idx])
        else:
            final.fit(X_all_fit, y_all_fit)

    joblib.dump({
        "model": final,
        "label_encoder": None,
        "meta": {
            "model": chosen_name,
            "feature_version": FEATURE_VERSION,
            "classes": sorted(set(y)),
            "sample_seconds": CUSTOM_SAMPLE_SECONDS,
            "keep_inversions": args.keep_inversions,
            "augmented": not args.no_augment,
            "n_train_base": int(len(X_tr)),
            "test_accuracy": round(float(scores[chosen_name][0]), 4),
            "test_macro_f1": round(float(scores[chosen_name][1]), 4),
            "refit_all": args.refit_all,
        },
    }, args.out)
    print(f"Saved {chosen_name.upper()} model -> {args.out}")


if __name__ == "__main__":
    main()
