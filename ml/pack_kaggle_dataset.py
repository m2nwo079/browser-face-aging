"""Pack the split images for the private Kaggle dataset (docs/model-plan.md 8-5).

Writes ml/outputs/kaggle_dataset/utkface-split.zip (not committed) with:
  UTKFace/<file>           the 18,943 aligned images of the frozen split, unchanged bytes
  utkface_split.csv        the frozen split
  utkface_manifest.csv     file names and SHA-256 (ml/make_manifest.py)
Entries are sorted, stored without recompression and carry a fixed timestamp, so the zip is
byte-identical on every run. The Kaggle notebook verifies every image against the manifest.

Usage: .venv/bin/python ml/pack_kaggle_dataset.py
"""

import csv
import hashlib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data/utkface-cropped/UTKFace"
SPLIT_DIR = ROOT / "ml/outputs/split"
OUT = ROOT / "ml/outputs/kaggle_dataset/utkface-split.zip"
FIXED_TIME = (1980, 1, 1, 0, 0, 0)


def add(zf, arcname, data):
    info = zipfile.ZipInfo(arcname, date_time=FIXED_TIME)
    info.compress_type = zipfile.ZIP_STORED
    info.external_attr = 0o644 << 16
    zf.writestr(info, data)


def main():
    with open(SPLIT_DIR / "utkface_manifest.csv") as f:
        manifest = {r["file"]: r["sha256"] for r in csv.DictReader(f)}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(OUT, "w") as zf:
        add(zf, "utkface_split.csv", (SPLIT_DIR / "utkface_split.csv").read_bytes())
        add(zf, "utkface_manifest.csv", (SPLIT_DIR / "utkface_manifest.csv").read_bytes())
        for name in sorted(manifest):
            data = (DATA_DIR / name).read_bytes()
            assert hashlib.sha256(data).hexdigest() == manifest[name], f"local file differs from manifest: {name}"
            add(zf, f"UTKFace/{name}", data)
    digest = hashlib.sha256(OUT.read_bytes()).hexdigest()
    print(f"{len(manifest)} images -> {OUT} ({OUT.stat().st_size / 1e6:.1f} MB), sha256 {digest}")


if __name__ == "__main__":
    main()
