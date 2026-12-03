"""UTKFace dataset over the fixed split CSV made by make_split.py.

Face alignment is a swappable step: pass any callable PIL.Image -> PIL.Image as
`align`. The default keeps the pre-aligned mirror images as they are, so a
different alignment can be dropped in after the alignment check.
"""

import csv
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF

import age as age_mod

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data/utkface-cropped/UTKFace"
SPLIT_CSV = ROOT / "ml/outputs/split/utkface_split.csv"
# Train duplicates dropped by the training loader (docs/model-plan.md 7-11, eval/build_lists.py).
TRAIN_DEDUP_DROP = ROOT / "eval/lists/train_dedup_drop.csv"
SIZE = 128


def identity(img):
    return img


def train_dedup_drop():
    with open(TRAIN_DEDUP_DROP) as f:
        return {r["file"] for r in csv.DictReader(f)}


class UTKFace(Dataset):
    """Yields (image [3,128,128] in [-1,1], normalized age [1], race int).

    exclude: file names to leave out. None means the default: the train split drops the
    duplicates in eval/lists/train_dedup_drop.csv (one image kept per duplicate group),
    val and test keep every image. Evaluation code passes its own lists explicitly.
    """

    def __init__(self, subset, align=identity, split_csv=SPLIT_CSV, data_dir=DATA_DIR, exclude=None):
        if exclude is None:
            exclude = train_dedup_drop() if subset == "train" else set()
        with open(split_csv) as f:
            self.rows = [r for r in csv.DictReader(f) if r["subset"] == subset and r["file"] not in exclude]
        self.align = align
        self.data_dir = Path(data_dir)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        img = self.align(Image.open(self.data_dir / row["file"]).convert("RGB"))
        img = TF.resize(img, [SIZE, SIZE], antialias=True)
        x = TF.to_tensor(img) * 2 - 1
        a = torch.tensor([age_mod.normalize(float(row["age"]))], dtype=torch.float32)
        return x, a, int(row["race"])
