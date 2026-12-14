"""
evaluate.py - measure chord-recognition accuracy (WCSR, via mir_eval) and run ablations.

Install once:   pip install mir_eval
Put this file next to app.py, then for example:

  # GuitarSet: acoustic guitar, 30 s excerpts, JAMS chord annotations
  python evaluate.py --dataset guitarset --root "D:\\GuitarSet" --limit 30 --preset ablation

  # IDMT-SMT-CHORDS (shared .lab per folder) or any dataset with 1-to-1 same-named .lab files
  python evaluate.py --dataset lab --root "IDMT-SMT-CHORDS\\guitar" --preset baseline

  # Evaluate a trained custom IDMT model
  python evaluate.py --dataset lab --root "IDMT-SMT-CHORDS\\guitar" --model custom --custom_model custom_chord_model.joblib

What you get (for the report):
  * duration-weighted WCSR per metric: root, majmin (triads), thirds, triads, sevenths, tetrads, mirex
  * seconds of processing per file and real-time factor (processing time / audio length)
  * eval_per_file.csv and eval_summary.csv
"""
import os
import re
import sys
import csv
import json
import argparse
import traceback
from pathlib import Path
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import app  # noqa: E402

METRICS = ["root", "majmin", "triads", "thirds", "sevenths", "tetrads", "mirex"]
AUDIO_EXT = {".wav", ".mp3", ".flac", ".m4a", ".ogg", ".mp4", ".mov"}

DEFAULTS = dict(
    USE_DEMUCS=False,
    DEMUCS_MODEL="htdemucs",
    CHORD_INPUT="full",
    TUNING_CORRECTION=False,
    BTC_TTA=False,
    BEAT_SYNC_CHORDS=False,
)

PRESETS = {
    "baseline": [
        ("BTC, full mix", dict()),
    ],
    "ablation": [
        ("A  BTC, full mix",                        dict()),
        ("B  + tuning correction",                  dict(TUNING_CORRECTION=True)),
        ("C  + tuning + TTA (3 passes)",            dict(TUNING_CORRECTION=True, BTC_TTA=True)),
        ("D  + tuning + beat-sync smoothing",       dict(TUNING_CORRECTION=True, BEAT_SYNC_CHORDS=True)),
        ("E  HTDemucs harmonic stems + tuning",     dict(USE_DEMUCS=True, CHORD_INPUT="harmonic", TUNING_CORRECTION=True)),
        ("F  HTDemucs-6s guitar stem + tuning",     dict(USE_DEMUCS=True, DEMUCS_MODEL="htdemucs_6s",
                                                          CHORD_INPUT="guitar", TUNING_CORRECTION=True)),
    ],
}


# ───────────────────────── reference parsers ─────────────────────────
def read_lab(path):
    intervals, labels = [], []
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 3:
                continue
            try:
                start, end = float(parts[0]), float(parts[1])
            except ValueError:
                continue
            if end <= start:
                continue
            intervals.append([start, end])
            labels.append(parts[2])
    return np.array(intervals, dtype=float), labels


def read_jams_chords(path, index):
    """GuitarSet has two chord annotations: [0] instructed (lead sheet), [1] performed (inferred)."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    chord_annotations = [a for a in data.get("annotations", [])
                         if str(a.get("namespace", "")).startswith("chord")]
    if not chord_annotations:
        raise ValueError("no chord annotation in " + str(path))
    annotation = chord_annotations[min(index, len(chord_annotations) - 1)]
    rows = annotation["data"]
    if isinstance(rows, dict):  # dense JAMS layout
        rows = [{"time": t, "duration": d, "value": v}
                for t, d, v in zip(rows["time"], rows["duration"], rows["value"])]
    intervals = [[r["time"], r["time"] + r["duration"]] for r in rows if r["duration"] > 0]
    labels = [str(r["value"]) for r in rows if r["duration"] > 0]
    return np.array(intervals, dtype=float), labels


# ───────────────────────── dataset discovery ─────────────────────────
def find_items(dataset, root, audio_kind, jams_index):
    root = Path(root)
    items = []
    if dataset == "guitarset":
        jams = {p.stem: p for p in root.rglob("*.jams")}
        for wav in sorted(root.rglob("*.wav")):
            m = re.match(r"^(.*)_(mic|mix)$", wav.stem)
            if not m or m.group(2) != audio_kind or m.group(1) not in jams:
                continue
            items.append((wav, lambda p=jams[m.group(1)]: read_jams_chords(p, jams_index)))
    else:
        audio_by_stem = {}
        audio_by_dir = defaultdict(list)
        for p in sorted(root.rglob("*")):
            if p.is_file() and p.suffix.lower() in AUDIO_EXT:
                audio_by_stem.setdefault(p.stem.lower(), p)
                audio_by_dir[p.parent].append(p)

        labs = sorted(root.rglob("*.lab"))
        labs_by_dir = defaultdict(list)
        for lab in labs:
            labs_by_dir[lab.parent].append(lab)

        paired_audio = set()
        # 1. Exact stem match (standard song datasets)
        for lab in labs:
            wav = audio_by_stem.get(lab.stem.lower())
            if wav and wav not in paired_audio:
                items.append((wav, lambda p=lab: read_lab(p)))
                paired_audio.add(wav)

        # 2. Shared single .lab per folder (e.g. IDMT-SMT-CHORDS guitar/guitar_annotation.lab)
        for folder, folder_labs in sorted(labs_by_dir.items()):
            if len(folder_labs) != 1:
                continue
            shared_lab = folder_labs[0]
            for wav in audio_by_dir.get(folder, []):
                if wav not in paired_audio:
                    items.append((wav, lambda p=shared_lab: read_lab(p)))
                    paired_audio.add(wav)
    return items


# ───────────────────────── scoring ─────────────────────────
def score(ref_i, ref_l, segments):
    import mir_eval
    if len(ref_i) == 0:
        return {m: 0.0 for m in METRICS}, 0.0
    ref_duration = float(ref_i.max() - ref_i.min())
    valid_segments = [s for s in (segments or []) if float(s["end"]) > float(s["start"])]
    if not valid_segments:
        return {m: 0.0 for m in METRICS}, ref_duration
    est_i = np.array([[float(s["start"]), float(s["end"])] for s in valid_segments], dtype=float)
    est_l = [s.get("label") or "N" for s in valid_segments]
    scores = mir_eval.chord.evaluate(ref_i, ref_l, est_i, est_l)
    return {m: float(scores[m]) for m in METRICS}, ref_duration


def apply_overrides(overrides, model_key, custom_model_path=""):
    settings = {**DEFAULTS, **overrides, "MODEL_MODE": model_key}
    if custom_model_path:
        settings["CUSTOM_MODEL_PATH"] = custom_model_path
    prev_demucs = getattr(app, "DEMUCS_MODEL", None)
    for key, value in settings.items():
        setattr(app, key, value)
    if prev_demucs != settings["DEMUCS_MODEL"]:
        app._models.pop("demucs", None)
        app._models.pop("demucs_name", None)
    return settings


def run_config(name, overrides, items, model_key, custom_model_path=""):
    apply_overrides(overrides, model_key, custom_model_path=custom_model_path)
    rows = []
    print(f"\n=== {name} ===")
    for n, (audio_path, load_ref) in enumerate(items, 1):
        try:
            ref_i, ref_l = load_ref()
            result = app.analyze_audio_file(str(audio_path))
            if model_key not in result["predictions"]:
                raise RuntimeError(
                    f"Model '{model_key}' produced no predictions (models_run={result.get('models_run')})."
                )
            segments = result["predictions"][model_key]
            metrics, ref_duration = score(ref_i, ref_l, segments)
            rows.append({
                "config": name, "file": audio_path.name, "duration": ref_duration,
                "seconds": result["timings"]["total"],
                "tuning_offset": result["tuning_offset_semitones"], **metrics
            })
            print(f"  [{n}/{len(items)}] {audio_path.name}  majmin={metrics['majmin']:.3f} "
                  f"sevenths={metrics['sevenths']:.3f}  {result['timings']['total']}s")
        except Exception as error:
            print(f"  [{n}/{len(items)}] {audio_path.name} FAILED: {error}")
            traceback.print_exc()
    return rows


def summarise(rows):
    """Duration-weighted mean across files (this is the standard WCSR aggregation)."""
    out = {}
    if not rows:
        return out
    weights = np.array([r["duration"] for r in rows], dtype=float)
    total_weight = float(np.sum(weights))
    if total_weight <= 0:
        weights = np.ones(len(rows), dtype=float)
        total_weight = float(len(rows))
    for m in METRICS:
        out[m] = float(np.average([r[m] for r in rows], weights=weights))
    out["files"] = len(rows)
    out["sec_per_file"] = float(np.mean([r["seconds"] for r in rows]))
    out["rtf"] = float(np.sum([r["seconds"] for r in rows]) / total_weight)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["guitarset", "lab"], required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--preset", choices=list(PRESETS), default="baseline")
    ap.add_argument("--limit", type=int, default=0, help="only the first N files (0 = all)")
    ap.add_argument("--audio_kind", choices=["mic", "mix"], default="mic", help="GuitarSet audio file")
    ap.add_argument("--jams_index", type=int, default=1,
                    help="GuitarSet chord annotation: 0 = instructed lead sheet, 1 = performed")
    ap.add_argument("--model", choices=["btc", "custom"], default="btc")
    ap.add_argument("--custom_model", default="",
                    help="Path to custom .joblib model (required if --model custom and CUSTOM_MODEL_PATH is unset)")
    ap.add_argument("--out_dir", default=".", help="Directory for eval_per_file.csv and eval_summary.csv")
    args = ap.parse_args()

    if args.model == "custom" and not (args.custom_model or app.CUSTOM_MODEL_PATH):
        print("Error: --model custom requires --custom_model <path> or CUSTOM_MODEL_PATH.")
        sys.exit(1)

    items = find_items(args.dataset, args.root, args.audio_kind, args.jams_index)
    if not items:
        print("No audio/annotation pairs found under", args.root)
        sys.exit(1)
    if args.limit:
        items = items[: args.limit]
    print(f"{len(items)} files, preset '{args.preset}', model '{args.model}'")

    all_rows, summary_rows = [], []
    for name, overrides in PRESETS[args.preset]:
        rows = run_config(name, overrides, items, args.model, custom_model_path=args.custom_model)
        all_rows += rows
        s = summarise(rows)
        if s:
            summary_rows.append({"config": name, **s})

    if not summary_rows:
        print("Nothing was evaluated successfully.")
        sys.exit(1)

    cols = ["config"] + METRICS + ["files", "sec_per_file", "rtf"]
    print("\n" + "=" * 100)
    print(f"{'config':<40}" + "".join(f"{m:>9}" for m in METRICS) + f"{'s/file':>9}{'RTF':>7}")
    for s in summary_rows:
        print(f"{s['config']:<40}" + "".join(f"{s[m]:>9.3f}" for m in METRICS)
              + f"{s['sec_per_file']:>9.1f}{s['rtf']:>7.2f}")
    print("=" * 100)
    print("majmin = major/minor triads (compare with your 85% target) | sevenths = extended chords")
    print("RTF = processing time / audio length (< 1 means faster than real time)")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    per_file_csv = out_dir / "eval_per_file.csv"
    summary_csv = out_dir / "eval_summary.csv"

    with open(per_file_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(summary_rows)
    print(f"Saved {per_file_csv} and {summary_csv}")


if __name__ == "__main__":
    main()
