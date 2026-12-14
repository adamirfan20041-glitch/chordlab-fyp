"""
download_datasets.py - download and verify open-license guitar chord datasets for ChordLab FYP.

Supports:
  1. GuitarSet (Zenodo record 3371780, CC-BY 4.0) — 360 real acoustic guitar performances
     with instructed & performed JAMS chord annotations.
     * annotations (~60 MB):  python download_datasets.py --dataset guitarset --annotations-only
     * full mic audio + ann:  python download_datasets.py --dataset guitarset --full
  2. Status check for local datasets (IDMT-SMT-CHORDS + GuitarSet):
     python download_datasets.py --status
"""
import os
import sys
import zipfile
import argparse
import urllib.request
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATASETS_DIR = BASE_DIR / "datasets"

GUITARSET_FILES = {
    "annotation": (
        "https://zenodo.org/records/3371780/files/annotation.zip?download=1",
        "annotation.zip",
    ),
    "audio_mono_mic": (
        "https://zenodo.org/records/3371780/files/audio_mono-mic.zip?download=1",
        "audio_mono-mic.zip",
    ),
}


def download_file(url, dest_path):
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.is_file() and dest_path.stat().st_size > 1024:
        print(f"Already downloaded: {dest_path.name} ({dest_path.stat().st_size / 1e6:.1f} MB)")
        return
    print(f"Downloading {dest_path.name} from Zenodo...")
    last_pct = [-1]

    def progress(block_num, block_size, total_size):
        if total_size <= 0:
            return
        pct = min(100, int(block_num * block_size * 100 / total_size))
        if pct >= last_pct[0] + 5 or pct == 100:
            last_pct[0] = pct
            mb = (block_num * block_size) / 1e6
            tot_mb = total_size / 1e6
            print(f"  {pct:3d}%  ({mb:.1f} / {tot_mb:.1f} MB)", flush=True)

    tmp = dest_path.with_suffix(dest_path.suffix + ".part")
    urllib.request.urlretrieve(url, tmp, reporthook=progress)
    tmp.replace(dest_path)
    print(f"Saved: {dest_path}")


def extract_zip(zip_path, target_dir):
    print(f"Extracting {zip_path.name} -> {target_dir} ...")
    target_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(target_dir)
    print("Done.")


def print_status():
    idmt_dir = BASE_DIR / "IDMT-SMT-CHORDS"
    gs_dir = DATASETS_DIR / "GuitarSet"

    print("=== ChordLab Dataset Status ===")
    if idmt_dir.is_dir():
        wavs = list(idmt_dir.rglob("*.wav"))
        labs = list(idmt_dir.rglob("*.lab"))
        print(f"[OK] IDMT-SMT-CHORDS : {len(wavs)} .wav files, {len(labs)} .lab files ({idmt_dir})")
    else:
        print(f"[--] IDMT-SMT-CHORDS : not found at {idmt_dir}")

    if gs_dir.is_dir():
        wavs = list(gs_dir.rglob("*.wav"))
        jams = list(gs_dir.rglob("*.jams"))
        print(f"[OK] GuitarSet       : {len(wavs)} .wav files, {len(jams)} .jams files ({gs_dir})")
    else:
        print(f"[--] GuitarSet       : not downloaded yet. Run: python download_datasets.py --dataset guitarset --full")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--status", action="store_true", help="Show local dataset status")
    ap.add_argument("--dataset", choices=["guitarset"], default=None)
    ap.add_argument("--annotations-only", action="store_true", help="Only download GuitarSet JAMS annotations (~60 MB)")
    ap.add_argument("--full", action="store_true", help="Download GuitarSet annotations + mono-mic audio (~715 MB)")
    ap.add_argument("--keep-zip", action="store_true", help="Keep downloaded .zip archives after extraction")
    args = ap.parse_args()

    if args.status or not args.dataset:
        print_status()
        if not args.dataset:
            return

    if args.dataset == "guitarset":
        gs_dir = DATASETS_DIR / "GuitarSet"
        keys = ["annotation"] if args.annotations_only and not args.full else ["annotation", "audio_mono_mic"]
        for key in keys:
            url, filename = GUITARSET_FILES[key]
            zpath = gs_dir / filename
            download_file(url, zpath)
            extract_zip(zpath, gs_dir / key)
            if not args.keep_zip and zpath.is_file():
                zpath.unlink()
        print_status()
        print("\nNext steps:")
        print(f'  Evaluate BTC on GuitarSet:  python evaluate.py --dataset guitarset --root "{gs_dir}" --limit 30 --preset ablation')
        print(f'  Train with GuitarSet added: python train_custom.py --data_root IDMT-SMT-CHORDS --guitarset_root "{gs_dir}" --refit_all')


if __name__ == "__main__":
    main()
