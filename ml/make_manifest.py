"""Write the SHA-256 manifest of every aligned image in the frozen split (docs/model-plan.md 8-1).

The Kaggle notebook checks the uploaded images against this file before training, so the
frozen split, the train dedup list and the evaluation exclusion lists apply to exactly the
same files. The manifest holds file names and hashes only, no images.

Usage: .venv/bin/python ml/make_manifest.py
"""

import csv
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data/utkface-cropped/UTKFace"
SPLIT_CSV = ROOT / "ml/outputs/split/utkface_split.csv"
OUT = ROOT / "ml/outputs/split/utkface_manifest.csv"


def main():
    with open(SPLIT_CSV) as f:
        files = sorted(r["file"] for r in csv.DictReader(f))
    with open(OUT, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "sha256"])
        for name in files:
            w.writerow([name, hashlib.sha256((DATA_DIR / name).read_bytes()).hexdigest()])
    split_sha = hashlib.sha256(SPLIT_CSV.read_bytes()).hexdigest()
    manifest_sha = hashlib.sha256(OUT.read_bytes()).hexdigest()
    print(f"{len(files)} files -> {OUT}")
    print(f"split csv sha256 {split_sha}")
    print(f"manifest sha256 {manifest_sha}")


if __name__ == "__main__":
    main()
