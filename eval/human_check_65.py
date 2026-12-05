"""Build the 65-year human check set (docs/model-plan.md 10-8 decision 3). Builds items only;
labeling is done by the planning owner on the local labeling page (--set aging-check).

Val main set only. Fixed seed. Items:
  generated: 10 source faces aged 20-39 per race (50), each rendered at target age 65 by the
             selected checkpoint's ONNX model
  controls:  20 real faces aged 60-69, 4 per race, shortfall filled with White
All 70 images are 128px PNGs from the same loader, shuffled with the seed and named item_001..070.

Hidden from the page: target age, generated or real, source face, age, race, model, MiVOLO and
regressor predictions, file names. The page reads only items.csv (item id, image, label).
key.csv maps item ids to their meaning and is not read by the labeling server. MiVOLO values are
computed only after labeling.

Usage: .venv/bin/python eval/human_check_65.py --model ml/outputs/onnx/hrfae_kaggle_s016000.onnx
"""

import argparse
import csv
import random
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ml"))
import age as age_mod  # noqa: E402
from data import UTKFace  # noqa: E402

OUT = ROOT / "eval/results/labeling/aging_check_65"
LISTS = ROOT / "eval/lists"
RACES = ["White", "Black", "Asian", "Indian", "Others"]
TARGET_AGE = 65
SOURCES_PER_RACE = 10
CONTROLS_PER_RACE = 4
CONTROLS_TOTAL = 20


def to_png(x, path):
    """[3,128,128] in [-1, 1] -> 8-bit PNG."""
    img = ((np.clip(x, -1, 1) + 1) * 127.5).round().astype(np.uint8).transpose(1, 2, 0)
    Image.fromarray(img).save(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    with open(LISTS / "main_exclusions.csv") as f:
        main_ex = {r["file"] for r in csv.DictReader(f) if r["split"] == "val"}
    ds = UTKFace("val", exclude=main_ex)
    rng = random.Random(args.seed)
    by = lambda lo, hi, race: [i for i, r in enumerate(ds.rows) if lo <= int(r["age"]) <= hi and int(r["race"]) == race]

    sources = []
    for k in range(len(RACES)):
        pool = by(20, 39, k)
        assert len(pool) >= SOURCES_PER_RACE, (RACES[k], len(pool))
        sources += rng.sample(pool, SOURCES_PER_RACE)
    controls = []
    for k in range(len(RACES)):
        pool = by(60, 69, k)
        controls += rng.sample(pool, min(CONTROLS_PER_RACE, len(pool)))
    white_rest = [i for i in by(60, 69, 0) if i not in controls]
    controls += rng.sample(white_rest, CONTROLS_TOTAL - len(controls))

    items = [("generated", i) for i in sources] + [("control", i) for i in controls]
    rng.shuffle(items)

    (OUT / "items").mkdir(parents=True, exist_ok=True)
    sess = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])
    target = np.array([age_mod.normalize(float(TARGET_AGE))], dtype=np.float32)
    item_rows, key_rows = [], []
    for n, (kind, i) in enumerate(items, 1):
        item_id = f"item_{n:03d}"
        x = ds[i][0].unsqueeze(0).numpy()
        if kind == "generated":
            x = sess.run(["output"], {"image": x, "age": target})[0]
        image = OUT / "items" / f"{item_id}.png"
        to_png(x[0], image)
        row = ds.rows[i]
        item_rows.append([item_id, str(image.relative_to(ROOT)), ""])
        key_rows.append([item_id, kind, row["file"], row["age"], RACES[int(row["race"])],
                         TARGET_AGE if kind == "generated" else ""])

    with open(OUT / "items.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item_id", "image", "label"])
        w.writerows(item_rows)
    with open(OUT / "key.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item_id", "kind", "file", "source_age", "race", "target_age"])
        w.writerows(key_rows)
    kinds = [k for k, _ in items]
    print(f"model {args.model}, seed {args.seed}: {kinds.count('generated')} generated, {kinds.count('control')} controls")
    for kind in ("generated", "control"):
        counts = {r: sum(1 for k in key_rows if k[1] == kind and k[4] == r) for r in RACES}
        print(f"  {kind} per race: {counts}")
    print(f"wrote {OUT / 'items.csv'} (page input) and {OUT / 'key.csv'} (hidden key, not served)")


if __name__ == "__main__":
    main()
