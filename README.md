# ChordLab

ChordLab is a full-stack web application that detects guitar chords from audio or video recordings and pairs them with synchronized SVG fretboard diagrams. Built as a Final Year Project for the Bachelor of Computer Science (Hons.) at Universiti Teknologi MARA (UiTM) Shah Alam.

## What it does

- **Audio and video ingestion:** Decodes WAV, MP3, FLAC, M4A, OGG, and common video formats with FFmpeg, then runs analysis in a background worker with live progress polling.
- **Stem separation and pitch correction:** Optionally isolates harmonic or guitar stems using HTDemucs (`htdemucs` / `htdemucs_6s`) and corrects off-A440 recordings via Librosa tuning estimation.
- **Dual chord recognition models:** Runs a Bi-directional Transformer (BTC, 170 chord classes, with optional 3-pass pitch-shift TTA) alongside a custom scikit-learn classifier trained on 60-D harmonic features (CQT, CENS, Bass-CQT, and Tonnetz) with 12-semitone circular augmentation.
- **Music metadata and post-processing:** Estimates musical key, tempo (BPM), and time signature, filters short transient blips, and supports beat-synchronous chord smoothing.
- **Guitarist tools:** Interactive SVG fretboard visualizer, Auto-Capo transposition helper, printable chord sheets, and Standard MIDI File (`.mid`) export.
- **User accounts and monitoring:** SQLite backend (`db_manager.py`) with hashed passwords, guest mode, 6-digit password reset codes, per-user analysis history, activity audit logs, and an admin dashboard.

## Tech stack

- **Backend:** Python, Flask, SQLite3, Werkzeug
- **Audio and ML:** PyTorch, Transformers (`puar-playground/btc-chord`), Demucs, Librosa, scikit-learn, SoundFile, FFmpeg, `mir_eval`
- **Frontend:** HTML, CSS, JavaScript, inline SVG fretboard rendering

## Project structure

```text
.
├── app.py                # Flask server, audio/ML pipeline, auth, MIDI export
├── db_manager.py         # SQLite schema initializer and admin CLI
├── train_custom.py       # 60-D feature extraction, 12-semitone augmentation & model training
├── train_model.py        # Earlier baseline training script
├── evaluate.py           # mir_eval WCSR benchmark and ablation runner
├── chop_audio.py         # Audio slicing utility
├── download_datasets.py  # Dataset download helper
├── templates/            # Landing, studio, auth, and admin HTML templates
├── static/               # Static assets
└── requirements.txt      # Python dependencies
```

## Running locally

### Prerequisites

- Python 3.10 or newer
- [FFmpeg](https://ffmpeg.org/) installed on `PATH` (or `ffmpeg.exe` placed in the project root on Windows)

### Setup

```bash
git clone https://github.com/adamirfan20041-glitch/chordlab-fyp.git
cd chordlab-fyp

python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:5001` in your browser. Pretrained HTDemucs and BTC model weights download automatically on first run.

### Optional configuration

All runtime flags can be controlled through environment variables:

| Variable | Default | Purpose |
| --- | --- | --- |
| `SECRET_KEY` | auto-generated `.chordlab_secret` | Flask session signing key |
| `USE_DEMUCS` | `true` | Enable or disable HTDemucs stem separation |
| `DEMUCS_MODEL` | `htdemucs` | Demucs model name (`htdemucs` or `htdemucs_6s`) |
| `CHORD_INPUT` | `harmonic` | Audio feed for chord model (`harmonic`, `full`, or `guitar`) |
| `MODEL_MODE` | `both` | Model selection (`both`, `btc`, or `custom`) |
| `TUNING_CORRECTION` | `true` | Shift off-A440 recordings back to standard pitch |
| `BTC_TTA` | `false` | Enable 3-pass pitch-shift test-time augmentation |
| `BEAT_SYNC_CHORDS` | `false` | Snap chord boundaries to detected beats |
| `SMTP_HOST`, `SMTP_PORT`, `SMTP_USER`, `SMTP_PASS`, `SMTP_FROM` | unset | Optional SMTP config for password-reset emails |

## Training, evaluation, and admin CLI

Train a custom 60-D harmonic classifier (requires IDMT-SMT-CHORDS or GuitarSet locally):

```bash
python train_custom.py --data_root IDMT-SMT-CHORDS --out custom_chord_model.joblib
```

Run duration-weighted WCSR evaluation (`root`, `majmin`, `triads`, `thirds`, `sevenths`, `tetrads`, `mirex`):

```bash
python evaluate.py --dataset lab --root "IDMT-SMT-CHORDS/guitar" --preset ablation
```

Inspect the SQLite database or create an admin user:

```bash
python db_manager.py --summary
python db_manager.py --create-admin admin@chordlab.local YourStrongPassword --name "ChordLab Admin"
```

## Author

Muhammad Adam Irfan Bin Muhammad Radzi  
Bachelor of Computer Science (Hons.), UiTM Shah Alam
