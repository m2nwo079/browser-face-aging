"""Make a fixed train/val/test split of aligned UTKFace, stratified by decade x race.

Every model is trained and evaluated on this split. The CSV holds file names
and labels only, no images. Ages 20-89 are kept; training code filters further.

Usage: .venv/bin/python ml/make_split.py [--seed 0]
"""

import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data/utkface-cropped/UTKFace"
OUT = ROOT / "ml/outputs/split/utkface_split.csv"
AGE_MIN, AGE_MAX = 20, 89
VAL_FRAC = TEST_FRAC = 0.1
RACES = ["White", "Black", "Asian", "Indian", "Others"]


def parse(name):
    """Return (age, gender, race) from 'age_gender_race_date.jpg.chip.jpg', or None."""
    parts = name.split("_")
    try:
        return int(parts[0]), int(parts[1]), int(parts[2])
    except (IndexError, ValueError):
        return None


def split(files, seed):
    """Assign each file to train/val/test within its decade x race cell.

    Cells too small to round to one val/test sample go fully to train.
    """
    cells = defaultdict(list)
    for name in sorted(files):
        labels = parse(name)
        if labels and AGE_MIN <= labels[0] <= AGE_MAX:
            age, _, race = labels
            cells[(age // 10 * 10, race)].append((name, labels))

    rng = random.Random(seed)
    rows = []
    for key in sorted(cells):
        items = cells[key]
        rng.shuffle(items)
        n_test = round(len(items) * TEST_FRAC)
        n_val = round(len(items) * VAL_FRAC)
        for i, (name, labels) in enumerate(items):
            subset = "test" if i < n_test else "val" if i < n_test + n_val else "train"
            rows.append((name, *labels, subset))
    return sorted(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    files = [p.name for p in DATA_DIR.glob("*.jpg")]
    rows = split(files, args.seed)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "age", "gender", "race", "subset"])
        writer.writerows(rows)

    counts = defaultdict(int)
    for _, age, _, race, subset in rows:
        counts[(age // 10 * 10, race, subset)] += 1
    print(f"{len(files)} files, {len(rows)} kept (age {AGE_MIN}-{AGE_MAX}), seed {args.seed}")
    for subset in ("train", "val", "test"):
        print(f"\n{subset}: {sum(v for k, v in counts.items() if k[2] == subset)}")
        print("decade " + " ".join(f"{r:>7}" for r in RACES))
        for d in range(AGE_MIN // 10 * 10, AGE_MAX + 1, 10):
            print(f"{d}s    " + " ".join(f"{counts[(d, r, subset)]:>7}" for r in range(len(RACES))))
    print(f"\nwrote {OUT}")


def demo():
    files = [f"{a}_0_{r}_x.jpg.chip.jpg" for a in range(20, 90) for r in range(5) for _ in range(3)]
    files += ["bad_name.jpg", "15_0_0_x.jpg.chip.jpg"]
    a, b = split(files, 0), split(files, 0)
    assert a == b, "same seed must give same split"
    assert len(a) == 70 * 5 * 3, "out-of-range and unparsable files are dropped"
    assert {r[4] for r in a} == {"train", "val", "test"}
    assert split(files, 1) != a, "different seed should change the split"


if __name__ == "__main__":
    demo()
    main()
