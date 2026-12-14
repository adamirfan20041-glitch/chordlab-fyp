"""
ChordLab — Guitar Chord Identification Backend (v5)
FFmpeg -> optional HTDemucs -> A440 Tuning Fix -> BTC Transformer (+ optional TTA) + Custom IDMT Model
Librosa: tempo / beat tracking / time signature / key + optional beat-synchronous smoothing
Auth: SQLite users, hashed passwords, guest mode, forgot/reset password, and analysis history.

Routes:
  GET  /                         Marketing landing page
  GET  /login                    Sign in page
  GET  /signup                   Create account page
  GET  /forgot-password          Forgot / reset password flow
  GET  /studio                   ChordLab audio analyser studio
  POST /analyze  (and POST /)    Upload audio and start background analysis
  GET  /progress/<job_id>        Poll job status and results
  GET  /api/history              Current user's recent analysis history
  GET  /test                     Health/configuration check
  POST /api/auth/*               Auth endpoints (signup, login, guest, logout, forgot-password, reset-password)
"""

import os
import re
import csv
import glob
import time
import uuid
import struct
import shutil
import sqlite3
import secrets
import hashlib
import smtplib
import threading
import traceback
import subprocess
import tempfile
from io import BytesIO, StringIO
from pathlib import Path
from collections import Counter
from email.message import EmailMessage

import numpy as np
from flask import (
    Flask, request, render_template, jsonify, Response,
    send_from_directory, send_file, session, redirect, url_for
)
from werkzeug.utils import secure_filename
from werkzeug.security import generate_password_hash, check_password_hash
import db_manager

app = Flask(__name__)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
STATIC_DIR = os.path.join(BASE_DIR, "static")
DB_PATH = os.path.join(BASE_DIR, "chordlab.db")
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(STATIC_DIR, exist_ok=True)


def _load_secret_key():
    env_key = os.environ.get("SECRET_KEY", "").strip()
    if env_key:
        return env_key
    key_file = os.path.join(BASE_DIR, ".chordlab_secret")
    if os.path.isfile(key_file):
        try:
            stored = open(key_file, "r", encoding="utf-8").read().strip()
            if stored:
                return stored
        except OSError:
            pass
    generated = secrets.token_hex(32)
    try:
        with open(key_file, "w", encoding="utf-8") as f:
            f.write(generated)
    except OSError:
        pass
    return generated


app.secret_key = _load_secret_key()
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"


# ------------------------------ CONFIG ------------------------------
def _env_flag(name, default):
    return os.environ.get(name, default).strip().lower() in ("1", "true", "yes", "on")


DEMUCS_MODEL = os.environ.get("DEMUCS_MODEL", "htdemucs")
USE_DEMUCS = _env_flag("USE_DEMUCS", "true")
HARMONIC_STEMS = ["bass", "other", "guitar", "piano"]
# CHORD_INPUT: "harmonic" (bass+other+guitar+piano stems) | "full" (whole mix) | "guitar" (needs DEMUCS_MODEL=htdemucs_6s)
CHORD_INPUT = os.environ.get("CHORD_INPUT", "harmonic").lower()

# --- accuracy options (all can be switched with environment variables) ---
TUNING_CORRECTION = _env_flag("TUNING_CORRECTION", "true")   # shift off-A440 recordings back to standard pitch
TUNING_MIN_OFFSET = float(os.environ.get("TUNING_MIN_OFFSET", "0.15"))  # semitones (0.15 = 15 cents)
BTC_TTA = _env_flag("BTC_TTA", "false")                      # 3x slower; majority vote over -1/0/+1 semitone passes
TTA_SHIFTS = (-1, 1)
BEAT_SYNC_CHORDS = _env_flag("BEAT_SYNC_CHORDS", "false")    # snap/smooth chord segments to detected beats

MODEL_MODE = os.environ.get("MODEL_MODE", "both").lower()        # both | btc | custom
BTC_REPO = os.environ.get("BTC_REPO", "puar-playground/btc-chord")
_DEFAULT_CUSTOM_MODEL = os.path.join(BASE_DIR, "custom_chord_model.joblib")
CUSTOM_MODEL_PATH = os.environ.get("CUSTOM_MODEL_PATH", "").strip()
if not CUSTOM_MODEL_PATH and os.path.isfile(_DEFAULT_CUSTOM_MODEL):
    CUSTOM_MODEL_PATH = _DEFAULT_CUSTOM_MODEL
CUSTOM_SAMPLE_SECONDS = float(os.environ.get("CUSTOM_SAMPLE_SECONDS", "2.0"))
FEATURE_VERSION = 2  # 60-D CQT + CENS + Bass-CQT + Tonnetz
MIN_CHORD_DURATION = 0.35
AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".m4a", ".ogg", ".aac", ".opus", ".wma",
                    ".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}  # video files: FFmpeg extracts the audio

NOTES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
FLAT_TO_SHARP = {
    "Db": "C#", "Eb": "D#", "Gb": "F#", "Ab": "G#", "Bb": "A#",
    "Cb": "B", "Fb": "E", "E#": "F", "B#": "C",
}
MAJOR_PROFILE = [6.35, 2.23, 3.48, 2.33, 4.98, 2.69, 3.34, 4.6, 2.5, 3.42, 2.61, 2.9]
MINOR_PROFILE = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]

QUALITY_MAP = {
    "maj": "", "min": "m", "7": "7", "maj7": "maj7", "min7": "m7",
    "dim": "dim", "aug": "aug", "dim7": "dim7", "hdim7": "m7b5",
    "minmaj7": "mMaj7", "sus2": "sus2", "sus4": "sus4",
    "6": "6", "min6": "m6", "maj6": "6", "9": "9", "maj9": "maj9", "min9": "m9",
    "5": "5",
}

_models = {}
_JOBS = {}
_JOBS_LOCK = threading.Lock()
_RUN_LOCK = threading.Lock()
_DB_LOCK = threading.Lock()


# ------------------------------ DATABASE & AUTH ------------------------------
def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with _DB_LOCK:
        db_manager.init_schema(DB_PATH)


init_db()

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def log_activity(user_id, email, action, detail=""):
    with _DB_LOCK:
        conn = get_db()
        try:
            conn.execute(
                "INSERT INTO activity_logs (user_id, email, action, detail, created_at) VALUES (?, ?, ?, ?, ?)",
                (user_id, email, action, detail, time.time())
            )
            conn.commit()
        finally:
            conn.close()


def current_user():
    uid = session.get("user_id")
    if uid:
        conn = get_db()
        try:
            row = conn.execute(
                "SELECT id, full_name, email, is_admin, created_at FROM users WHERE id = ?", (uid,)
            ).fetchone()
            if row:
                return {
                    "id": row["id"],
                    "full_name": row["full_name"],
                    "email": row["email"],
                    "is_admin": bool(row["is_admin"]),
                    "is_guest": False,
                }
        finally:
            conn.close()
        session.pop("user_id", None)
    if session.get("is_guest"):
        return {
            "id": None,
            "full_name": "Guest Guitarist",
            "email": None,
            "is_admin": False,
            "is_guest": True,
        }
    return None


def _hash_code(code):
    return hashlib.sha256(code.strip().encode("utf-8")).hexdigest()


def _try_send_reset_email(to_email, full_name, code, reset_url):
    host = os.environ.get("SMTP_HOST", "").strip()
    if not host:
        return False
    port = int(os.environ.get("SMTP_PORT", "587"))
    user = os.environ.get("SMTP_USER", "").strip()
    password = os.environ.get("SMTP_PASS", "").strip()
    sender = os.environ.get("SMTP_FROM", user or "noreply@chordlab.local")
    msg = EmailMessage()
    msg["Subject"] = "ChordLab — Password Reset Verification Code"
    msg["From"] = sender
    msg["To"] = to_email
    msg.set_content(
        f"Hi {full_name},\n\n"
        f"Your ChordLab password reset code is: {code}\n"
        f"It expires in 15 minutes.\n\n"
        f"Or open this link directly:\n{reset_url}\n\n"
        f"If you did not request this, you can safely ignore this email."
    )
    try:
        with smtplib.SMTP(host, port, timeout=15) as server:
            server.starttls()
            if user and password:
                server.login(user, password)
            server.send_message(msg)
        return True
    except Exception as error:
        print("SMTP send failed (falling back to local dev preview):", error)
        return False


def _save_analysis_history(user_id, filename, result):
    if not result or not result.get("success"):
        return
    chords = result.get("chords") or []
    unique_count = len({c.get("chord") for c in chords if c.get("chord") and c.get("chord") != "N"})
    email = None
    with _DB_LOCK:
        conn = get_db()
        try:
            if user_id:
                row = conn.execute("SELECT email FROM users WHERE id = ?", (user_id,)).fetchone()
                email = row["email"] if row else None
            conn.execute(
                """INSERT INTO analyses
                   (user_id, filename, key_name, tempo, time_signature,
                    total_chords, unique_chords, duration, model_used, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    user_id, filename, result.get("key"), result.get("tempo"),
                    result.get("time_signature"), len(chords), unique_count,
                    result.get("duration"), result.get("selected_model"), time.time()
                )
            )
            conn.execute(
                "INSERT INTO activity_logs (user_id, email, action, detail, created_at) VALUES (?, ?, ?, ?, ?)",
                (
                    user_id, email or "guest", "analyze",
                    f"{filename} ({result.get('key')}, {result.get('tempo')} BPM, {len(chords)} chords)",
                    time.time()
                )
            )
            conn.commit()
        finally:
            conn.close()


# ------------------------------ JOBS / PROGRESS ------------------------------
def new_job():
    job_id = uuid.uuid4().hex[:12]
    with _JOBS_LOCK:
        now = time.time()
        for key in [k for k, v in _JOBS.items()
                    if v["status"] != "running" and now - v["created"] > 3600]:
            del _JOBS[key]
        _JOBS[job_id] = {
            "status": "running", "percent": 0, "stage": "Queued",
            "result": None, "error": None, "created": now
        }
    return job_id


def set_progress(job_id, percent, stage=None):
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if job:
            job["percent"] = max(job["percent"], min(99, int(percent)))
            if stage:
                job["stage"] = stage


def finish_job(job_id, result=None, error=None):
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if not job:
            return
        if error:
            job["status"], job["error"] = "error", str(error)
        else:
            job["status"], job["percent"], job["stage"] = "done", 100, "Done"
            job["result"] = result


# ------------------------------ DEVICES / MODELS ------------------------------
def get_device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def get_demucs():
    if not USE_DEMUCS:
        return None
    if "demucs" not in _models or _models.get("demucs_name") != DEMUCS_MODEL:
        from demucs.pretrained import get_model
        print("Loading Demucs:", DEMUCS_MODEL)
        model = get_model(DEMUCS_MODEL)
        model.to(get_device())
        model.eval()
        _models["demucs"] = model
        _models["demucs_name"] = DEMUCS_MODEL
    return _models["demucs"]


def get_btc():
    if "btc" not in _models:
        from transformers import AutoModel
        print("Loading BTC:", BTC_REPO)
        _models["btc"] = AutoModel.from_pretrained(BTC_REPO, trust_remote_code=True)
        if hasattr(_models["btc"], "eval"):
            _models["btc"].eval()
    return _models["btc"]


def get_custom_model():
    if not CUSTOM_MODEL_PATH:
        return None
    if "custom" not in _models or _models.get("custom_path") != CUSTOM_MODEL_PATH:
        import joblib
        if not os.path.isfile(CUSTOM_MODEL_PATH):
            raise FileNotFoundError(
                f"CUSTOM_MODEL_PATH does not exist: {CUSTOM_MODEL_PATH}"
            )
        artifact = joblib.load(CUSTOM_MODEL_PATH)
        if isinstance(artifact, dict) and "model" in artifact:
            meta = artifact.get("meta") or {}
            loaded = {
                "model": artifact["model"],
                "label_encoder": artifact.get("label_encoder"),
                "feature_version": int(meta.get("feature_version", 1)),
            }
        else:
            loaded = {"model": artifact, "label_encoder": None, "feature_version": 1}
        if not hasattr(loaded["model"], "predict"):
            raise TypeError("Custom model artifact must expose predict(X).")
        _models["custom"] = loaded
        _models["custom_path"] = CUSTOM_MODEL_PATH
    return _models["custom"]


# ------------------------------ AUDIO HELPERS ------------------------------
def to_mono(audio):
    return audio.mean(axis=0) if audio.ndim == 2 else audio


def load_audio_stereo(path, sr):
    import librosa
    audio, _ = librosa.load(path, sr=sr, mono=False)
    if audio.ndim == 1:
        audio = np.stack([audio, audio])
    elif audio.shape[0] > 2:
        audio = audio[:2]
    return audio.astype(np.float32)


def separate_stems(wav_path, on_progress=None):
    """Return ({stem: ndarray(channels, samples)}, samplerate)."""
    import torch
    from demucs.apply import apply_model

    model = get_demucs()
    if model is None:
        raise RuntimeError("HTDemucs is disabled.")
    sr = model.samplerate
    audio = load_audio_stereo(wav_path, sr)
    wav = torch.from_numpy(audio).float()
    total = wav.shape[-1]

    try:
        segment_samples = int(float(model.models[0].segment) * sr)
    except Exception:
        segment_samples = int(7.8 * sr)

    def callback(data):
        try:
            if on_progress and data.get("state") == "end":
                fraction = min(
                    1.0,
                    (data.get("segment_offset", 0) + segment_samples) / max(total, 1)
                )
                on_progress(fraction)
        except Exception:
            pass

    reference = wav.mean(0)
    wav = (wav - reference.mean()) / (reference.std() + 1e-8)
    with torch.no_grad():
        separated = apply_model(
            model, wav[None], device=get_device(), split=True,
            overlap=0.25, progress=False, callback=callback
        )[0]
    separated = separated * reference.std() + reference.mean()
    return {
        name: separated[i].cpu().numpy()
        for i, name in enumerate(model.sources)
    }, sr


def resolve_ffmpeg():
    """Prefer bundled ffmpeg.exe in BASE_DIR, then PATH."""
    local_exe = os.path.join(BASE_DIR, "ffmpeg.exe")
    if os.path.isfile(local_exe):
        return local_exe
    return shutil.which("ffmpeg") or "ffmpeg"


def convert_to_wav(source_path, destination_path):
    command = [
        resolve_ffmpeg(), "-hide_banner", "-loglevel", "error", "-i", source_path,
        "-vn", "-acodec", "pcm_s16le", "-ar", "44100", "-ac", "2",
        "-y", destination_path
    ]
    completed = subprocess.run(
        command, capture_output=True, text=True, timeout=600
    )
    if completed.returncode != 0 or not os.path.isfile(destination_path):
        detail = (completed.stderr or completed.stdout or "Unknown FFmpeg error")[-2000:]
        raise RuntimeError(f"FFmpeg conversion failed: {detail}")


# ------------------------------ CHORD LABEL HELPERS ------------------------------
def parse_harte_label(label):
    """
    Parse a simple Harte-style label into root, quality and optional bass degree.
    Examples: C:maj, C:maj/3, C:maj7/7, F#:min, A:hdim7.
    """
    if not label or label in ("N", "X"):
        return {"root": None, "quality": None, "bass_degree": None, "label": "N"}
    base, separator, bass = label.partition("/")
    if ":" in base:
        root, quality = base.split(":", 1)
    else:
        root, quality = base, "maj"
    quality = quality or "maj"
    return {
        "root": FLAT_TO_SHARP.get(root, root),
        "quality": quality,
        "bass_degree": bass if separator else None,
        "label": label
    }


def harte_to_name(label, include_inversion=False):
    """Convert Harte notation to display notation without discarding the source label."""
    parsed = parse_harte_label(label)
    if parsed["root"] is None:
        return "N"
    quality = QUALITY_MAP.get(parsed["quality"], parsed["quality"])
    name = parsed["root"] + quality
    if include_inversion and parsed["bass_degree"]:
        degree_to_interval = {"3": "3", "5": "5", "7": "7"}
        interval = degree_to_interval.get(parsed["bass_degree"], parsed["bass_degree"])
        name = f"{name}/{interval}"
    return name


def chord_fields(label):
    parsed = parse_harte_label(label)
    if parsed["root"] is None:
        return {
            "label": "N", "chord": "N", "chord_simple": "N",
            "root": None, "quality": None, "bass_degree": None
        }
    simple = harte_to_name(label, include_inversion=False)
    detailed = harte_to_name(label, include_inversion=True)
    return {
        "label": label,
        "chord": detailed,
        "chord_simple": simple,
        "root": parsed["root"],
        "quality": parsed["quality"],
        "bass_degree": parsed["bass_degree"]
    }


def split_root(name):
    if len(name) >= 2 and name[1] in ("#", "b"):
        root, rest = name[:2], name[2:]
    else:
        root, rest = name[0], name[1:]
    return FLAT_TO_SHARP.get(root, root), rest


def merge_same(segments):
    merged = []
    for segment in segments:
        if segment["end"] <= segment["start"]:
            continue
        seg = dict(segment)
        if merged and seg["start"] < merged[-1]["end"]:
            seg["start"] = merged[-1]["end"]
            if seg["end"] <= seg["start"]:
                continue
        if (merged and merged[-1].get("label") == seg.get("label")
                and merged[-1].get("model") == seg.get("model")):
            merged[-1]["end"] = seg["end"]
        else:
            merged.append(seg)
    return merged


def clean_segments(segments, min_dur=MIN_CHORD_DURATION):
    """Merge identical neighbours and absorb ultra-short transient blips into the best neighbour."""
    segs = merge_same(segments)
    if min_dur <= 0 or len(segs) <= 1:
        return segs

    # Pass 1: eliminate A -> short blip -> A sandwiches first
    cleaned = [dict(s) for s in segs]
    i = 0
    while i < len(cleaned):
        seg = cleaned[i]
        dur = seg["end"] - seg["start"]
        if dur < min_dur and seg.get("chord_simple") != "N":
            prev_seg = cleaned[i - 1] if i > 0 else None
            next_seg = cleaned[i + 1] if i + 1 < len(cleaned) else None
            same_model_prev = prev_seg is not None and prev_seg.get("model") == seg.get("model")
            same_model_next = next_seg is not None and next_seg.get("model") == seg.get("model")

            if same_model_prev and same_model_next and prev_seg.get("label") == next_seg.get("label"):
                prev_seg["end"] = next_seg["end"]
                del cleaned[i:i + 2]
                continue
            elif same_model_prev and same_model_next:
                prev_dur = prev_seg["end"] - prev_seg["start"]
                next_dur = next_seg["end"] - next_seg["start"]
                if next_dur > prev_dur:
                    next_seg["start"] = seg["start"]
                else:
                    prev_seg["end"] = seg["end"]
                del cleaned[i]
                continue
            elif same_model_prev:
                prev_seg["end"] = seg["end"]
                del cleaned[i]
                continue
            elif same_model_next:
                next_seg["start"] = seg["start"]
                del cleaned[i]
                continue
        i += 1
    return merge_same(cleaned)


def align_segments_to_beats(segments, beat_times, duration):
    """Snap chord segments to detected beats using duration-weighted voting per beat interval."""
    if not segments or beat_times is None or len(beat_times) < 4:
        return segments
    boundaries = [0.0] + [float(b) for b in beat_times if 0.05 < float(b) < duration - 0.05] + [float(duration)]
    model_name = segments[0].get("model", "btc")
    aligned = []
    for b_start, b_end in zip(boundaries[:-1], boundaries[1:]):
        if b_end <= b_start:
            continue
        weights = Counter()
        conf_num, conf_den = {}, {}
        for seg in segments:
            ov = min(b_end, seg["end"]) - max(b_start, seg["start"])
            if ov <= 0:
                continue
            lbl = seg.get("label", "N")
            weights[lbl] += ov
            if seg.get("confidence") is not None:
                conf_num[lbl] = conf_num.get(lbl, 0.0) + float(seg["confidence"]) * ov
                conf_den[lbl] = conf_den.get(lbl, 0.0) + ov
        if not weights:
            continue
        winner = weights.most_common(1)[0][0]
        conf = round(conf_num[winner] / conf_den[winner], 3) if conf_den.get(winner) else None
        aligned.append({
            **chord_fields(winner),
            "start": round(b_start, 3),
            "end": round(b_end, 3),
            "confidence": conf,
            "model": model_name,
        })
    return merge_same(aligned)


# ------------------------------ CUSTOM MODEL FEATURES ------------------------------
def _extract_custom_features_v1(audio, sr):
    """Legacy 52-value feature vector (chroma_stft mean/std + MFCC mean/std)."""
    import librosa
    mono = to_mono(audio).astype(np.float32)
    if len(mono) < int(sr * 0.25):
        mono = np.pad(mono, (0, int(sr * 0.25) - len(mono)))
    chroma = librosa.feature.chroma_stft(y=mono, sr=sr, n_fft=4096, hop_length=512)
    mfcc = librosa.feature.mfcc(y=mono, sr=sr, n_mfcc=13, n_fft=2048, hop_length=512)
    features = np.concatenate([
        chroma.mean(axis=1), chroma.std(axis=1),
        mfcc.mean(axis=1), mfcc.std(axis=1)
    ])
    return features.astype(np.float32)


def features_from_cqt_mag(cqt_mag, sr=22050):
    """Compute the 60-D v2 feature vector from a 60-bin (5-octave C2..B6) CQT magnitude slice."""
    import librosa
    if cqt_mag.shape[1] == 0:
        return np.zeros(60, dtype=np.float32)
    cqt_raw = cqt_mag.reshape(5, 12, -1).sum(axis=0)
    cqt = librosa.util.normalize(cqt_raw, norm=2, axis=0)

    bass_raw = cqt_mag[:24].reshape(2, 12, -1).sum(axis=0)
    bass = librosa.util.normalize(bass_raw, norm=2, axis=0)

    l1 = cqt_raw / (np.sum(np.abs(cqt_raw), axis=0, keepdims=True) + 1e-8)
    quant = (
        (l1 >= 0.4).astype(np.float32)
        + (l1 >= 0.2).astype(np.float32)
        + (l1 >= 0.1).astype(np.float32)
        + (l1 >= 0.05).astype(np.float32)
    ) * 0.25
    cens = librosa.util.normalize(quant, norm=2, axis=0)
    tonnetz = librosa.feature.tonnetz(chroma=cens, sr=sr)

    features = np.concatenate([
        cqt.mean(axis=1),
        cqt.std(axis=1),
        cens.mean(axis=1),
        bass.mean(axis=1),
        tonnetz.mean(axis=1),
        tonnetz.std(axis=1),
    ])
    return np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def extract_custom_features(audio, sr, version=FEATURE_VERSION):
    """
    v2 (default) 60-value timbre-invariant harmonic feature vector computed from ONE CQT pass:
      - CQT chroma mean (12) + std (12)       [indices  0:24]
      - CENS chroma mean (12)                 [indices 24:36]
      - Bass-register CQT chroma mean (12)    [indices 36:48] (C2..B3 for root/inversion clarity)
      - Tonnetz from CENS mean (6) + std (6)  [indices 48:60]

    v1 (legacy) 52-value vector kept for backwards compatibility with older .joblib models.
    """
    if version == 1:
        return _extract_custom_features_v1(audio, sr)

    import librosa
    mono = to_mono(audio).astype(np.float32)
    target_sr = 22050
    if sr != target_sr:
        mono = librosa.resample(mono, orig_sr=sr, target_sr=target_sr)
    min_len = int(target_sr * 0.25)
    if len(mono) < min_len:
        mono = np.pad(mono, (0, min_len - len(mono)))
    peak = float(np.max(np.abs(mono)))
    if peak > 1e-6:
        mono = mono / peak

    cqt_mag = np.abs(librosa.cqt(
        y=mono, sr=target_sr, hop_length=512,
        fmin=librosa.note_to_hz("C2"), n_bins=60, bins_per_octave=12,
    ))
    return features_from_cqt_mag(cqt_mag, sr=target_sr)


def confidence_from_model(model, feature_row):
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(feature_row)
        return float(np.max(probabilities[0]))
    if hasattr(model, "decision_function"):
        scores = np.asarray(model.decision_function(feature_row)).reshape(-1)
        if scores.size:
            shifted = scores - np.max(scores)
            exp_scores = np.exp(shifted)
            return float(np.max(exp_scores / (np.sum(exp_scores) + 1e-12)))
    return None


def predict_custom_segments(audio, sr, duration, on_progress=None):
    custom = get_custom_model()
    if custom is None:
        return None
    model = custom["model"]
    encoder = custom["label_encoder"]
    feat_ver = custom.get("feature_version", 1)
    window = max(0.5, CUSTOM_SAMPLE_SECONDS)
    total_windows = int(np.ceil(duration / window))
    segments = []

    for index in range(total_windows):
        start = index * window
        end = min(duration, start + window)
        start_sample = int(start * sr)
        end_sample = min(len(audio), int(end * sr))
        clip = audio[start_sample:end_sample]
        if len(clip) == 0:
            continue
        feature_row = extract_custom_features(clip, sr, version=feat_ver).reshape(1, -1)
        predicted = model.predict(feature_row)[0]
        if encoder is not None:
            predicted = encoder.inverse_transform([predicted])[0]
        raw_label = str(predicted)
        fields = chord_fields(raw_label)
        confidence = confidence_from_model(model, feature_row)
        segments.append({
            **fields, "start": round(start, 3), "end": round(end, 3),
            "confidence": round(confidence, 4) if confidence is not None else None,
            "model": "custom"
        })
        if on_progress:
            on_progress((index + 1) / max(total_windows, 1))
    return clean_segments(segments, min_dur=0.0)


# ------------------------------ TEMPO / TIME SIGNATURE / KEY ------------------------------
def detect_time_signature(beat_strengths):
    if len(beat_strengths) < 8:
        return "4/4"
    norm = beat_strengths / (np.max(beat_strengths) + 1e-8)
    scores = {}
    for length in (3, 4, 6, 8):
        if len(norm) < length * 2:
            continue
        count = len(norm) - length
        scores[length] = float(np.sum(norm[:count] * norm[length:length + count]) / count)
    if not scores:
        return "4/4"
    best = max(scores, key=scores.get)
    return {3: "3/4", 4: "4/4", 6: "6/8", 8: "8/8"}.get(best, "4/4")


def detect_key(chroma, chords=None):
    pitch_distribution = np.sum(chroma, axis=1)
    if np.sum(pitch_distribution) > 0:
        pitch_distribution = pitch_distribution / np.sum(pitch_distribution)

    best_key, best_score, all_scores = "C major", -1.0, {}
    for index in range(12):
        for mode, profile in (("major", MAJOR_PROFILE), ("minor", MINOR_PROFILE)):
            score = np.corrcoef(
                pitch_distribution, np.roll(np.array(profile), index)
            )[0, 1]
            if np.isnan(score):
                continue
            all_scores[f"{NOTES[index]} {mode}"] = score
            if score > best_score:
                best_score, best_key = score, f"{NOTES[index]} {mode}"

    if chords:
        minor_weights, major_weights = {}, {}
        for chord in chords:
            if chord.get("chord_simple") == "N":
                continue
            root, rest = split_root(chord["chord_simple"])
            duration = chord["end"] - chord["start"]
            is_minor = (
                (rest.startswith("m") and not rest.startswith("maj"))
                or rest.startswith("dim")
            )
            bucket = minor_weights if is_minor else major_weights
            bucket[root] = bucket.get(root, 0.0) + duration
        if minor_weights and sum(minor_weights.values()) >= sum(major_weights.values()):
            root = max(minor_weights, key=minor_weights.get)
            candidate = root + " minor"
            if candidate in all_scores and all_scores[candidate] >= best_score * 0.80:
                best_key, best_score = candidate, all_scores[candidate]

    return best_key, round(float(best_score), 3)


# ------------------------------ ACCURACY HELPERS ------------------------------
def transpose_label(label, semitones):
    """Transpose the ROOT of a Harte label: ('C:maj7', 2) -> 'D:maj7'. 'N' is unchanged.
    Also canonicalises enharmonic flats to sharps (e.g. 'Bb:maj' -> 'A#:maj').
    The bass degree after '/' is relative to the root, so it stays as is."""
    if not label or label in ("N", "X"):
        return label
    base, separator, bass = label.partition("/")
    root, colon, quality = base.partition(":")
    root = FLAT_TO_SHARP.get(root, root)
    if root not in NOTES:
        return label
    new_root = NOTES[(NOTES.index(root) + int(semitones)) % 12]
    return new_root + colon + quality + (separator + bass if separator else "")


def labels_at(segments, times):
    """segments: sorted list of (start, end, label[, ...]). Label at each time ('N' where uncovered)."""
    starts = np.array([s[0] for s in segments])
    out = []
    for t in times:
        i = int(np.searchsorted(starts, t, side="right")) - 1
        out.append(segments[i][2] if i >= 0 and t < segments[i][1] else "N")
    return out


def vote_segments(runs, step=0.05):
    """Frame-level majority vote across several segment lists.
    Each segment is (start, end, label) or (start, end, label, confidence).
    runs[0] is the reference (un-shifted) run and wins ties.
    Returns [(start, end, label, agreement_or_confidence)]."""
    runs = [sorted(r) for r in runs if r]
    if not runs:
        return []
    if len(runs) == 1:
        return [
            (seg[0], seg[1], seg[2], seg[3] if len(seg) > 3 else None)
            for seg in runs[0]
        ]

    t_end = max(r[-1][1] for r in runs)
    times = np.arange(0.0, t_end, step) + step / 2.0
    per_run = [labels_at(r, times) for r in runs]

    voted, agreement = [], []
    for k in range(len(times)):
        votes = Counter(run[k] for run in per_run)
        top = max(votes.values())
        winners = {label for label, count in votes.items() if count == top}
        voted.append(next(run[k] for run in per_run if run[k] in winners))
        agreement.append(top / len(per_run))

    out, begin = [], 0
    for k in range(1, len(times) + 1):
        if k == len(times) or voted[k] != voted[begin]:
            out.append((
                begin * step,
                min(k * step, t_end),
                voted[begin],
                float(np.mean(agreement[begin:k])),
            ))
            begin = k
    return out


def correct_tuning(audio, sr):
    """If the recording is clearly out of tune with A440, shift it back.
    Returns (audio, estimated_offset_in_semitones). Returns MONO audio when it shifts."""
    import librosa
    mono = to_mono(audio).astype(np.float32)
    try:
        offset = float(librosa.estimate_tuning(y=mono, sr=sr))
    except Exception as error:
        print("Tuning estimation skipped:", error)
        return audio, 0.0
    if abs(offset) < TUNING_MIN_OFFSET:
        return audio, offset
    try:
        return librosa.effects.pitch_shift(mono, sr=sr, n_steps=-offset), offset
    except Exception as error:
        print("Tuning correction skipped:", error)
        return audio, offset


# ------------------------------ BTC PREDICTION ------------------------------
def _btc_raw_segments(mono, sr):
    """One BTC pass. Returns [(start, end, harte_label, confidence)]."""
    import soundfile as sf
    model = get_btc()
    temp_path = os.path.join(tempfile.gettempdir(), uuid.uuid4().hex[:8] + "_btc.wav")
    try:
        sf.write(temp_path, mono, sr)
        rows = model.predict(temp_path)
    finally:
        try:
            os.remove(temp_path)
        except OSError:
            pass
    return [
        (
            float(r.get("start", 0.0)),
            float(r.get("end", 0.0)),
            transpose_label(str(r.get("chord", "N")), 0),
            r.get("confidence"),
        )
        for r in rows
    ]


def predict_btc_segments(audio, sr, tta=None):
    """Returns (segments, tta_used).
    With TTA the audio is also pitch-shifted by TTA_SHIFTS semitones, each prediction is
    transposed back, and the three predictions are combined by majority vote."""
    import librosa
    use_tta = BTC_TTA if tta is None else tta
    mono = to_mono(audio).astype(np.float32)

    runs = [_btc_raw_segments(mono, sr)]
    if use_tta:
        for shift in TTA_SHIFTS:
            try:
                shifted = librosa.effects.pitch_shift(mono, sr=sr, n_steps=float(shift))
                raw = _btc_raw_segments(shifted, sr)
                runs.append([(s, e, transpose_label(label, -shift)) for s, e, label, _ in raw])
            except Exception as error:
                print(f"TTA shift {shift} skipped:", error)

    segments = []
    for start, end, label, agreement in vote_segments(runs):
        segments.append({
            **chord_fields(label),
            "start": round(start, 3),
            "end": round(end, 3),
            "confidence": round(float(agreement), 3) if agreement is not None else None,
            "model": "btc",
        })
    return clean_segments(segments), len(runs) > 1


# ------------------------------ ANALYSIS PIPELINE ------------------------------
def analyze_audio_file(filepath, progress=None, output_name=None):
    """Full pipeline: FFmpeg -> (HTDemucs) -> tempo/beats -> tuning fix -> BTC / custom model -> key.
    Reusable by the web app AND by evaluate.py. It never deletes `filepath`."""
    import librosa
    import soundfile as sf

    progress = progress or (lambda percent, stage=None: None)
    timings, started = {}, time.time()
    temporary_files = []

    def lap(name, since):
        timings[name] = round(time.time() - since, 2)

    try:
        t = time.time()
        progress(3, "Converting audio with FFmpeg...")
        wav_path = os.path.join(UPLOAD_DIR, uuid.uuid4().hex[:8] + "_audio.wav")
        temporary_files.append(wav_path)
        convert_to_wav(filepath, wav_path)
        lap("convert", t)

        t = time.time()
        stems = {}
        if USE_DEMUCS:
            progress(8, "Loading HTDemucs...")
            get_demucs()
            progress(15, "Separating instruments with HTDemucs...")

            def demucs_progress(fraction):
                progress(15 + fraction * 35, f"Separating instruments... {int(fraction * 100)}%")

            stems, sr = separate_stems(wav_path, on_progress=demucs_progress)
            full_mix = sum(stems.values())
            available = [stems[name] for name in HARMONIC_STEMS if name in stems]
            harmonic = sum(available) if available else full_mix
            drums = stems.get("drums", full_mix)
            separation_used = True
        else:
            progress(8, "Loading audio without source separation...")
            sr = 44100
            original, _ = librosa.load(wav_path, sr=sr, mono=False)
            if original.ndim == 1:
                original = np.stack([original, original])
            full_mix = original.astype(np.float32)
            harmonic = full_mix
            drums = full_mix
            separation_used = False
        lap("separate", t)

        duration = full_mix.shape[-1] / float(sr)

        # Which signal goes to the chord model
        if not separation_used or CHORD_INPUT == "full":
            chord_audio, chord_input_used = full_mix, "full"
        elif CHORD_INPUT == "guitar" and "guitar" in stems:
            chord_audio, chord_input_used = stems["guitar"], "guitar"
        else:
            if CHORD_INPUT == "guitar":
                print("CHORD_INPUT=guitar needs DEMUCS_MODEL=htdemucs_6s; using harmonic stems.")
            chord_audio, chord_input_used = harmonic, "harmonic"

        t = time.time()
        progress(52, "Detecting tempo and time signature...")
        drums_mono = to_mono(drums)
        tempo, beat_frames = librosa.beat.beat_track(y=drums_mono, sr=sr, hop_length=512)
        tempo = float(np.atleast_1d(tempo)[0])
        beat_times = librosa.frames_to_time(beat_frames, sr=sr, hop_length=512) if len(beat_frames) else np.array([])
        onset_envelope = librosa.onset.onset_strength(y=drums_mono, sr=sr, hop_length=512)
        beat_strengths = (
            onset_envelope[beat_frames]
            if len(beat_frames) and len(onset_envelope) > np.max(beat_frames)
            else np.array([])
        )
        time_signature = detect_time_signature(beat_strengths)
        lap("tempo", t)

        # Tuning fix (only acts when the recording is clearly off A440)
        tuning_offset, tuning_corrected = 0.0, False
        if TUNING_CORRECTION:
            t = time.time()
            progress(54, "Checking instrument tuning...")
            corrected, tuning_offset = correct_tuning(chord_audio, sr)
            tuning_corrected = corrected is not chord_audio
            chord_audio = corrected
            lap("tuning", t)

        t = time.time()
        predictions, tta_used = {}, False
        if MODEL_MODE in ("both", "btc"):
            label = "Recognising chords with BTC Transformer"
            progress(60, label + (" (TTA)..." if BTC_TTA else "..."))
            btc_segs, tta_used = predict_btc_segments(chord_audio, sr)
            if BEAT_SYNC_CHORDS:
                btc_segs = align_segments_to_beats(btc_segs, beat_times, duration)
            predictions["btc"] = btc_segs

        if MODEL_MODE in ("both", "custom"):
            if not CUSTOM_MODEL_PATH:
                if MODEL_MODE == "custom":
                    raise RuntimeError("MODEL_MODE=custom but CUSTOM_MODEL_PATH is not configured.")
            elif os.path.isfile(CUSTOM_MODEL_PATH):
                progress(76, "Recognising chords with custom IDMT model...")
                custom_segs = predict_custom_segments(to_mono(chord_audio), sr, duration)
                if BEAT_SYNC_CHORDS and custom_segs:
                    custom_segs = align_segments_to_beats(custom_segs, beat_times, duration)
                predictions["custom"] = custom_segs
            elif MODEL_MODE == "custom":
                raise FileNotFoundError(f"CUSTOM_MODEL_PATH does not exist: {CUSTOM_MODEL_PATH}")
        lap("chords", t)

        # Both model outputs are returned independently (no unvalidated fusion).
        if MODEL_MODE == "custom":
            selected_model = "custom"
        elif MODEL_MODE == "btc":
            selected_model = "btc"
        else:
            selected_model = "btc" if "btc" in predictions else "custom"
        selected_chords = predictions.get(selected_model, [])
        if not selected_chords and predictions:
            selected_model = next(iter(predictions))
            selected_chords = predictions[selected_model]

        t = time.time()
        progress(88, "Detecting musical key...")
        chroma_kwargs = {"y": to_mono(harmonic), "sr": sr, "hop_length": 512}
        if TUNING_CORRECTION:
            chroma_kwargs["tuning"] = tuning_offset
        chroma = librosa.feature.chroma_cqt(**chroma_kwargs)
        chroma = librosa.util.normalize(chroma, axis=0)
        key, key_confidence = detect_key(chroma, selected_chords)
        lap("key", t)

        audio_url = None
        if output_name:
            progress(96, "Saving playback audio...")
            sf.write(os.path.join(STATIC_DIR, output_name), to_mono(full_mix), sr)
            audio_url = "/static/" + output_name

        timings["total"] = round(time.time() - started, 2)
        return {
            "success": True,
            "predictions": predictions,
            "selected_model": selected_model,
            "chords": selected_chords,
            "audio_url": audio_url,
            "total_chords": len(selected_chords),
            "duration": round(duration, 3),
            "tempo": round(tempo, 1),
            "time_signature": time_signature,
            "key": key,
            "key_confidence": key_confidence,
            "chord_input": CHORD_INPUT,
            "chord_input_used": chord_input_used,
            "demucs_used": separation_used,
            "tuning_offset_semitones": round(tuning_offset, 3),
            "tuning_corrected": tuning_corrected,
            "tta_used": tta_used,
            "beat_sync_used": BEAT_SYNC_CHORDS,
            "timings": timings,
            "models_run": list(predictions.keys()),
            "output_format": "simple_and_detailed",
        }
    finally:
        for path in temporary_files:
            try:
                os.remove(path)
            except OSError:
                pass


def run_job(job_id, filepath, user_id=None, original_filename="recording"):
    """Background-thread wrapper used by the web page."""
    try:
        set_progress(job_id, 1, "Waiting for a free analysis slot...")
        with _RUN_LOCK:
            for old_file in glob.glob(os.path.join(STATIC_DIR, "output_*.wav")):
                try:
                    os.remove(old_file)
                except OSError:
                    pass
            result = analyze_audio_file(
                filepath,
                progress=lambda percent, stage=None: set_progress(job_id, percent, stage),
                output_name=f"output_{job_id}.wav",
            )
        _save_analysis_history(user_id, original_filename, result)
        finish_job(job_id, result=result)
    except Exception as error:
        traceback.print_exc()
        finish_job(job_id, error=str(error))
    finally:
        try:
            os.remove(filepath)
        except OSError:
            pass


# ------------------------------ PAGE ROUTES ------------------------------
@app.route("/", methods=["GET"])
def landing():
    return render_template("landing.html", user=current_user())


@app.route("/login", methods=["GET"])
def login_page():
    user = current_user()
    if user and not user["is_guest"]:
        return redirect(url_for("studio"))
    return render_template("auth.html", mode="login", reset_token="", reset_email="")


@app.route("/signup", methods=["GET"])
def signup_page():
    user = current_user()
    if user and not user["is_guest"]:
        return redirect(url_for("studio"))
    return render_template("auth.html", mode="signup", reset_token="", reset_email="")


@app.route("/forgot-password", methods=["GET"])
def forgot_password_page():
    return render_template("auth.html", mode="forgot", reset_token="", reset_email="")


@app.route("/reset-password", methods=["GET"])
def reset_password_page():
    token = request.args.get("token", "").strip()
    email = request.args.get("email", "").strip()
    return render_template("auth.html", mode="reset", reset_token=token, reset_email=email)


@app.route("/guest", methods=["GET"])
def guest_redirect():
    session.clear()
    session["is_guest"] = True
    return redirect(url_for("studio"))


@app.route("/studio", methods=["GET"])
def studio():
    user = current_user()
    if not user:
        return redirect(url_for("login_page", next="/studio"))
    return render_template("index.html", user=user)


# ------------------------------ AUTH API ROUTES ------------------------------
@app.route("/api/auth/me", methods=["GET"])
def api_auth_me():
    user = current_user()
    return jsonify({"authenticated": user is not None, "user": user})


@app.route("/api/auth/signup", methods=["POST"])
def api_signup():
    data = request.get_json(silent=True) or {}
    full_name = str(data.get("full_name", "")).strip()
    email = str(data.get("email", "")).strip().lower()
    password = str(data.get("password", ""))

    if len(full_name) < 2:
        return jsonify({"success": False, "error": "Please enter your full name (at least 2 characters)."}), 400
    if not EMAIL_RE.match(email):
        return jsonify({"success": False, "error": "Please enter a valid email address."}), 400
    if len(password) < 8:
        return jsonify({"success": False, "error": "Password must be at least 8 characters long."}), 400

    pw_hash = generate_password_hash(password)
    with _DB_LOCK:
        conn = get_db()
        try:
            existing = conn.execute("SELECT id FROM users WHERE email = ?", (email,)).fetchone()
            if existing:
                return jsonify({"success": False, "error": "An account with this email already exists. Try signing in."}), 409
            cur = conn.execute(
                "INSERT INTO users (full_name, email, password_hash, created_at) VALUES (?, ?, ?, ?)",
                (full_name, email, pw_hash, time.time())
            )
            conn.commit()
            user_id = cur.lastrowid
        finally:
            conn.close()

    session.clear()
    session["user_id"] = user_id
    log_activity(user_id, email, "signup", f"New user registered: {full_name}")
    return jsonify({
        "success": True,
        "redirect": "/studio",
        "user": {"id": user_id, "full_name": full_name, "email": email, "is_admin": False, "is_guest": False},
    })


@app.route("/api/auth/login", methods=["POST"])
def api_login():
    data = request.get_json(silent=True) or {}
    email = str(data.get("email", "")).strip().lower()
    password = str(data.get("password", ""))
    remember = bool(data.get("remember", True))

    if not email or not password:
        return jsonify({"success": False, "error": "Please enter both your email and password."}), 400

    conn = get_db()
    try:
        row = conn.execute(
            "SELECT id, full_name, email, password_hash, is_admin FROM users WHERE email = ?", (email,)
        ).fetchone()
    finally:
        conn.close()

    if not row or not check_password_hash(row["password_hash"], password):
        log_activity(None, email, "login_failed", "Invalid credentials")
        return jsonify({"success": False, "error": "Invalid email or password."}), 401

    session.clear()
    session["user_id"] = row["id"]
    session.permanent = remember
    log_activity(row["id"], row["email"], "login", "Signed in")
    return jsonify({
        "success": True,
        "redirect": "/studio",
        "user": {
            "id": row["id"], "full_name": row["full_name"], "email": row["email"],
            "is_admin": bool(row["is_admin"]), "is_guest": False
        },
    })


@app.route("/api/auth/guest", methods=["POST"])
def api_guest():
    session.clear()
    session["is_guest"] = True
    log_activity(None, "guest", "guest_session", "Entered studio as guest")
    return jsonify({"success": True, "redirect": "/studio"})


@app.route("/api/auth/logout", methods=["POST"])
def api_logout():
    u = current_user()
    if u:
        log_activity(u.get("id"), u.get("email") or "guest", "logout", "Signed out")
    session.clear()
    return jsonify({"success": True, "redirect": "/"})


@app.route("/api/auth/forgot-password", methods=["POST"])
def api_forgot_password():
    data = request.get_json(silent=True) or {}
    email = str(data.get("email", "")).strip().lower()
    if not EMAIL_RE.match(email):
        return jsonify({"success": False, "error": "Please enter a valid email address."}), 400

    conn = get_db()
    try:
        user = conn.execute("SELECT id, full_name, email FROM users WHERE email = ?", (email,)).fetchone()
    finally:
        conn.close()

    if not user:
        return jsonify({
            "success": False,
            "error": "No account was found for that email address. Double-check the spelling or sign up."
        }), 404

    code = f"{secrets.randbelow(1000000):06d}"
    token = secrets.token_urlsafe(24)
    now = time.time()
    expires_at = now + 900  # 15 minutes

    with _DB_LOCK:
        conn = get_db()
        try:
            conn.execute("UPDATE password_resets SET used = 1 WHERE user_id = ? AND used = 0", (user["id"],))
            conn.execute(
                """INSERT INTO password_resets (user_id, code_hash, token, expires_at, used, created_at)
                   VALUES (?, ?, ?, ?, 0, ?)""",
                (user["id"], _hash_code(code), token, expires_at, now)
            )
            conn.commit()
        finally:
            conn.close()

    reset_url = f"{request.host_url.rstrip('/')}/reset-password?token={token}&email={email}"
    emailed = _try_send_reset_email(email, user["full_name"], code, reset_url)

    payload = {
        "success": True,
        "email": email,
        "emailed": emailed,
        "expires_minutes": 15,
        "message": (
            "We sent a 6-digit reset code to your email."
            if emailed else
            "Reset code generated (local dev preview — configure SMTP_HOST to send real emails)."
        ),
    }
    if not emailed:
        payload["dev_code"] = code
        payload["dev_reset_url"] = reset_url
    return jsonify(payload)


@app.route("/api/auth/reset-password", methods=["POST"])
def api_reset_password():
    data = request.get_json(silent=True) or {}
    email = str(data.get("email", "")).strip().lower()
    code = str(data.get("code", "")).strip()
    token = str(data.get("token", "")).strip()
    new_password = str(data.get("new_password", ""))

    if len(new_password) < 8:
        return jsonify({"success": False, "error": "New password must be at least 8 characters long."}), 400
    if not code and not token:
        return jsonify({"success": False, "error": "Please enter the 6-digit verification code."}), 400

    now = time.time()
    with _DB_LOCK:
        conn = get_db()
        try:
            if token:
                reset_row = conn.execute(
                    """SELECT pr.id, pr.user_id, pr.expires_at, pr.used
                       FROM password_resets pr
                       WHERE pr.token = ?""",
                    (token,)
                ).fetchone()
            else:
                reset_row = conn.execute(
                    """SELECT pr.id, pr.user_id, pr.expires_at, pr.used
                       FROM password_resets pr
                       JOIN users u ON u.id = pr.user_id
                       WHERE u.email = ? AND pr.code_hash = ?
                       ORDER BY pr.created_at DESC LIMIT 1""",
                    (email, _hash_code(code))
                ).fetchone()

            if not reset_row or reset_row["used"]:
                return jsonify({"success": False, "error": "Invalid or already used verification code."}), 400
            if now > reset_row["expires_at"]:
                return jsonify({"success": False, "error": "This verification code has expired. Please request a new one."}), 400

            conn.execute(
                "UPDATE users SET password_hash = ? WHERE id = ?",
                (generate_password_hash(new_password), reset_row["user_id"])
            )
            conn.execute("UPDATE password_resets SET used = 1 WHERE id = ?", (reset_row["id"],))
            conn.commit()
        finally:
            conn.close()

    return jsonify({"success": True, "message": "Password updated! You can now sign in with your new password."})


@app.route("/api/history", methods=["GET"])
def api_history():
    user = current_user()
    if not user or user["is_guest"]:
        return jsonify({"success": True, "items": []})
    conn = get_db()
    try:
        rows = conn.execute(
            """SELECT id, filename, key_name, tempo, time_signature,
                      total_chords, unique_chords, duration, model_used, created_at
               FROM analyses WHERE user_id = ?
               ORDER BY created_at DESC LIMIT 12""",
            (user["id"],)
        ).fetchall()
    finally:
        conn.close()
    return jsonify({"success": True, "items": [dict(r) for r in rows]})


# ------------------------------ ANALYSIS & HEALTH ROUTES ------------------------------
@app.route("/test", methods=["GET"])
def test():
    try:
        device = get_device()
    except Exception:
        device = "cpu"
    return jsonify({
        "status": "ok",
        "device": device,
        "demucs_enabled": USE_DEMUCS,
        "demucs_model": DEMUCS_MODEL if USE_DEMUCS else None,
        "model_mode": MODEL_MODE,
        "btc_configured": MODEL_MODE in ("both", "btc"),
        "custom_model_configured": bool(CUSTOM_MODEL_PATH and os.path.isfile(CUSTOM_MODEL_PATH)),
        "chord_input": CHORD_INPUT,
        "tuning_correction": TUNING_CORRECTION,
        "tuning_min_offset": TUNING_MIN_OFFSET,
        "btc_tta": BTC_TTA,
        "beat_sync_chords": BEAT_SYNC_CHORDS,
        "feature_version": FEATURE_VERSION,
        "ffmpeg_path": resolve_ffmpeg(),
    })


def _handle_analyze_upload():
    try:
        if "file" not in request.files:
            return jsonify({"success": False, "error": "No file field was uploaded."}), 400
        uploaded_file = request.files["file"]
        if not uploaded_file.filename:
            return jsonify({"success": False, "error": "No file was selected."}), 400

        safe_name = secure_filename(uploaded_file.filename)
        extension = Path(safe_name).suffix.lower()
        if extension not in AUDIO_EXTENSIONS:
            return jsonify({
                "success": False,
                "error": f"Unsupported audio format: {extension or 'unknown'}"
            }), 400

        filepath = os.path.join(
            UPLOAD_DIR, uuid.uuid4().hex[:8] + "_" + safe_name
        )
        uploaded_file.save(filepath)
        job_id = new_job()
        user = current_user()
        user_id = user["id"] if (user and not user["is_guest"]) else None
        thread = threading.Thread(
            target=run_job, args=(job_id, filepath, user_id, uploaded_file.filename), daemon=True
        )
        thread.start()
        return jsonify({"success": True, "job_id": job_id})
    except Exception as error:
        traceback.print_exc()
        return jsonify({"success": False, "error": str(error)}), 500


@app.route("/analyze", methods=["POST"])
def analyze():
    return _handle_analyze_upload()


@app.route("/", methods=["POST"])
def analyze_root_compat():
    return _handle_analyze_upload()


@app.route("/progress/<job_id>", methods=["GET"])
def progress(job_id):
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if not job:
            return jsonify({
                "status": "error", "error": "Unknown job",
                "percent": 0, "stage": ""
            }), 404
        return jsonify({
            key: job[key]
            for key in ("status", "percent", "stage", "result", "error")
        })


@app.route("/favicon.ico", methods=["GET"])
def favicon():
    return send_from_directory(STATIC_DIR, "favicon.svg", mimetype="image/svg+xml")


# ------------------------------ ADMIN MONITORING ROUTES ------------------------------
def _require_admin():
    user = current_user()
    if not user or not user.get("is_admin"):
        return None
    return user


@app.route("/admin", methods=["GET"])
def admin_dashboard():
    user = current_user()
    if not user:
        return redirect(url_for("login_page", next="/admin"))
    if not user.get("is_admin"):
        return redirect(url_for("studio"))
    return render_template("admin.html", user=user)


@app.route("/api/admin/overview", methods=["GET"])
def api_admin_overview():
    if not _require_admin():
        return jsonify({"success": False, "error": "Admin access required."}), 403
    conn = get_db()
    try:
        stats = {
            "users": conn.execute("SELECT COUNT(*) FROM users").fetchone()[0],
            "admins": conn.execute("SELECT COUNT(*) FROM users WHERE is_admin = 1").fetchone()[0],
            "analyses": conn.execute("SELECT COUNT(*) FROM analyses").fetchone()[0],
            "password_resets": conn.execute("SELECT COUNT(*) FROM password_resets").fetchone()[0],
            "db_size_kb": round(os.path.getsize(DB_PATH) / 1024.0, 1) if os.path.isfile(DB_PATH) else 0.0,
        }
        users = [dict(r) for r in conn.execute("""
            SELECT u.id, u.full_name, u.email, u.is_admin, u.created_at,
                   COUNT(a.id) AS analyses_count
            FROM users u
            LEFT JOIN analyses a ON a.user_id = u.id
            GROUP BY u.id
            ORDER BY u.created_at DESC
        """).fetchall()]
        analyses = [dict(r) for r in conn.execute("""
            SELECT a.id, COALESCE(u.email, 'guest') AS email, a.filename, a.key_name,
                   a.tempo, a.time_signature, a.total_chords, a.unique_chords,
                   a.duration, a.model_used, a.created_at
            FROM analyses a
            LEFT JOIN users u ON u.id = a.user_id
            ORDER BY a.created_at DESC LIMIT 50
        """).fetchall()]
        logs = [dict(r) for r in conn.execute(
            "SELECT id, user_id, email, action, detail, created_at FROM activity_logs ORDER BY created_at DESC LIMIT 60"
        ).fetchall()]
    finally:
        conn.close()
    return jsonify({"success": True, "stats": stats, "users": users, "analyses": analyses, "logs": logs})


@app.route("/api/admin/users/<int:uid>/toggle-admin", methods=["POST"])
def api_admin_toggle_role(uid):
    admin = _require_admin()
    if not admin:
        return jsonify({"success": False, "error": "Admin access required."}), 403
    if admin["id"] == uid:
        return jsonify({"success": False, "error": "You cannot revoke your own admin role."}), 400
    with _DB_LOCK:
        conn = get_db()
        try:
            row = conn.execute("SELECT id, email, is_admin FROM users WHERE id = ?", (uid,)).fetchone()
            if not row:
                return jsonify({"success": False, "error": "User not found."}), 404
            new_val = 0 if row["is_admin"] else 1
            conn.execute("UPDATE users SET is_admin = ? WHERE id = ?", (new_val, uid))
            conn.commit()
        finally:
            conn.close()
    log_activity(admin["id"], admin["email"], "admin_role", f"Set is_admin={new_val} for {row['email']}")
    return jsonify({"success": True, "is_admin": bool(new_val)})


@app.route("/api/admin/users/<int:uid>", methods=["DELETE"])
def api_admin_delete_user(uid):
    admin = _require_admin()
    if not admin:
        return jsonify({"success": False, "error": "Admin access required."}), 403
    if admin["id"] == uid:
        return jsonify({"success": False, "error": "You cannot delete your own admin account."}), 400
    with _DB_LOCK:
        conn = get_db()
        try:
            row = conn.execute("SELECT email FROM users WHERE id = ?", (uid,)).fetchone()
            if not row:
                return jsonify({"success": False, "error": "User not found."}), 404
            conn.execute("DELETE FROM password_resets WHERE user_id = ?", (uid,))
            conn.execute("DELETE FROM analyses WHERE user_id = ?", (uid,))
            conn.execute("DELETE FROM users WHERE id = ?", (uid,))
            conn.commit()
        finally:
            conn.close()
    log_activity(admin["id"], admin["email"], "admin_delete", f"Deleted user {row['email']}")
    return jsonify({"success": True})


@app.route("/api/admin/export/<table_name>", methods=["GET"])
def api_admin_export_csv(table_name):
    if not _require_admin():
        return jsonify({"success": False, "error": "Admin access required."}), 403
    queries = {
        "users": "SELECT id, full_name, email, is_admin, created_at FROM users ORDER BY id",
        "analyses": "SELECT * FROM analyses ORDER BY created_at DESC",
        "logs": "SELECT * FROM activity_logs ORDER BY created_at DESC",
    }
    sql = queries.get(table_name)
    if not sql:
        return jsonify({"success": False, "error": "Unknown export table."}), 404
    conn = get_db()
    try:
        cur = conn.execute(sql)
        headers = [d[0] for d in cur.description]
        rows = cur.fetchall()
    finally:
        conn.close()
    buf = StringIO()
    w = csv.writer(buf)
    w.writerow(headers)
    for r in rows:
        w.writerow([r[h] for h in headers])
    return Response(
        buf.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": f"attachment; filename=chordlab_{table_name}.csv"},
    )


@app.route("/api/admin/download-db", methods=["GET"])
def api_admin_download_db():
    if not _require_admin():
        return jsonify({"success": False, "error": "Admin access required."}), 403
    return send_file(DB_PATH, mimetype="application/x-sqlite3", as_attachment=True, download_name="chordlab.db")


@app.route("/static/<path:filename>", methods=["GET"])
def serve_static(filename):
    response = send_from_directory(STATIC_DIR, filename)
    response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"
    return response


# ------------------------------ MIDI EXPORT ------------------------------
CHORD_INTERVALS = {
    "maj": (0, 4, 7),
    "min": (0, 3, 7),
    "7": (0, 4, 7, 10),
    "maj7": (0, 4, 7, 11),
    "min7": (0, 3, 7, 10),
    "dim": (0, 3, 6),
    "aug": (0, 4, 8),
    "dim7": (0, 3, 6, 9),
    "hdim7": (0, 3, 6, 10),
    "minmaj7": (0, 3, 7, 11),
    "sus2": (0, 2, 7),
    "sus4": (0, 5, 7),
    "6": (0, 4, 7, 9),
    "maj6": (0, 4, 7, 9),
    "min6": (0, 3, 7, 9),
    "9": (0, 4, 7, 10, 14),
    "maj9": (0, 4, 7, 11, 14),
    "min9": (0, 3, 7, 10, 14),
    "5": (0, 7, 12),
}


def _vlq(value):
    """Encode non-negative int as MIDI Variable-Length Quantity."""
    value = max(0, int(value))
    out = [value & 0x7F]
    value >>= 7
    while value:
        out.append((value & 0x7F) | 0x80)
        value >>= 7
    return bytes(reversed(out))


def _chord_to_midi_notes(chord_name, semitone_shift=0):
    """Convert display chord name (e.g. 'C#m7', 'G', 'Amaj7/3') to guitar-range MIDI notes."""
    if not chord_name or chord_name == "N":
        return []
    clean = str(chord_name).strip().split("/")[0]
    root, rest = split_root(clean)
    if root not in NOTES:
        return []
    root_idx = (NOTES.index(root) + int(semitone_shift)) % 12
    # Map display quality suffix back to intervals
    q_lookup = {
        "": "maj", "m": "min", "7": "7", "maj7": "maj7", "m7": "min7",
        "dim": "dim", "aug": "aug", "dim7": "dim7", "m7b5": "hdim7",
        "mMaj7": "minmaj7", "sus2": "sus2", "sus4": "sus4",
        "6": "6", "m6": "min6", "9": "9", "maj9": "maj9", "m9": "min9", "5": "5",
    }
    quality = q_lookup.get(rest)
    if quality is None:
        quality = "min" if (rest.startswith("m") and not rest.startswith("maj")) else "maj"
    intervals = CHORD_INTERVALS.get(quality, (0, 4, 7))
    # Guitar-friendly voicing around E3 (MIDI 52)
    base_midi = 48 + root_idx
    if base_midi < 45:
        base_midi += 12
    notes = [base_midi + iv for iv in intervals]
    return [n for n in notes if 21 <= n <= 108]


def build_chord_midi(chords, tempo=120.0, semitone_shift=0, track_name="ChordLab Chords"):
    """Build a valid Standard MIDI File (Type 0) with tempo meta-event and chord voicings."""
    tpq = 480
    bpm = max(30.0, min(260.0, float(tempo or 120.0)))
    us_per_quarter = int(round(60_000_000.0 / bpm))
    ticks_per_sec = tpq * (bpm / 60.0)

    events = []
    # Track name & Acoustic Guitar (steel) patch (GM program 25)
    name_bytes = track_name.encode("ascii", errors="ignore")[:60]
    events.append((0, 0, bytes([0xFF, 0x03]) + _vlq(len(name_bytes)) + name_bytes))
    events.append((0, 1, bytes([0xFF, 0x51, 0x03]) + us_per_quarter.to_bytes(3, "big")))
    events.append((0, 2, bytes([0xC0, 25])))  # Program Change: Acoustic Guitar (steel)

    for seg in chords or []:
        start = max(0.0, float(seg.get("start", 0.0)))
        end = max(start, float(seg.get("end", start)))
        if end - start < 0.05:
            continue
        notes = _chord_to_midi_notes(seg.get("chord_simple") or seg.get("chord"), semitone_shift=semitone_shift)
        if not notes:
            continue
        t_on = int(round(start * ticks_per_sec))
        t_off = max(t_on + 1, int(round(end * ticks_per_sec)) - 10)
        for n in notes:
            events.append((t_on, 4, bytes([0x90, n, 84])))
            events.append((t_off, 3, bytes([0x80, n, 0])))

    events.sort(key=lambda e: (e[0], e[1]))
    track_data = bytearray()
    last_tick = 0
    for tick, _, payload in events:
        delta = max(0, tick - last_tick)
        track_data.extend(_vlq(delta))
        track_data.extend(payload)
        last_tick = tick
    track_data.extend(b"\x00\xFF\x2F\x00")  # End of Track

    header = b"MThd" + struct.pack(">IHHH", 6, 0, 1, tpq)
    track = b"MTrk" + struct.pack(">I", len(track_data)) + bytes(track_data)
    return header + track


@app.route("/api/export/midi", methods=["POST"])
def api_export_midi():
    data = request.get_json(silent=True) or {}
    chords = data.get("chords") or []
    tempo = float(data.get("tempo") or 120.0)
    semitone_shift = int(data.get("semitone_shift") or 0)
    title = re.sub(r"[^A-Za-z0-9_\- ]+", "", str(data.get("title") or "chordlab_chords")).strip() or "chordlab_chords"
    midi_bytes = build_chord_midi(chords, tempo=tempo, semitone_shift=semitone_shift, track_name=title)
    filename = title.replace(" ", "_") + ".mid"
    return send_file(
        BytesIO(midi_bytes),
        mimetype="audio/midi",
        as_attachment=True,
        download_name=filename,
    )


if __name__ == "__main__":
    # For local development only. Use a production WSGI server when deploying.
    app.run(debug=True, use_reloader=False, host="127.0.0.1", port=5001)
