"""Evaluation harness: runs an exported ONNX generator on the fixed split and
reports metrics per decade x race (dataset race labels), never only overall.

Runs on the validation split by default. The test split is for final reporting
only and needs --use-test.

Metrics:
  continuity  timelapse smoothness. Each image is aged across a grid of target
              ages and consecutive frames are compared (mean abs pixel diff).
              step   mean step between consecutive frames
              jump   max step / median step (1 = even). Undefined (nan) when the
                     median step is near zero.
              total  mean abs diff between the first and last frame. Near zero
                     means the model ignores the age input: "static output".
              Continuity alone cannot catch a static model (it scores as
              perfectly smooth), so always read it together with static count.
  age         NOT MEASURED yet (needs the evaluation age model, see docs/model-plan.md).
  identity    NOT MEASURED yet (needs the evaluation face recognition model).

Evaluation models must differ from the training-loss models (CLAUDE.md).

Usage: .venv/bin/python eval/harness.py --model ml/outputs/onnx/cgan.onnx [--limit 5] [--frames 15] [--use-test]
"""

import argparse
import csv
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ml"))
import age as age_mod  # noqa: E402
from data import UTKFace  # noqa: E402

RACES = ["White", "Black", "Asian", "Indian", "Others"]
OUT_DIR = ROOT / "eval/results"
# One 8-bit pixel level in the [-1, 1] range. Below this, frames look identical.
EPS = 2 / 255


def pick(dataset, limit, seed):
    """Indices of up to `limit` images per decade x race cell, seeded."""
    cells = defaultdict(list)
    for i, row in enumerate(dataset.rows):
        cells[(int(row["age"]) // 10 * 10, int(row["race"]))].append(i)
    rng = random.Random(seed)
    chosen = []
    for key in sorted(cells):
        idx = cells[key]
        chosen += rng.sample(idx, min(limit, len(idx))) if limit else idx
    return chosen


def continuity(frames):
    """frames: [T,3,H,W] in [-1,1]. Returns (mean step, jump ratio or nan, total change)."""
    steps = np.abs(np.diff(frames, axis=0)).mean(axis=(1, 2, 3))
    median = np.median(steps)
    jump = float(steps.max() / median) if median > EPS / len(steps) else float("nan")
    total = float(np.abs(frames[-1] - frames[0]).mean())
    return float(steps.mean()), jump, total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--limit", type=int, default=0, help="max images per decade x race cell, 0 = all")
    parser.add_argument("--frames", type=int, default=15, help="timelapse frames from 20 to 89")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--use-test", action="store_true", help="final reporting only")
    args = parser.parse_args()

    subset = "test" if args.use_test else "val"
    if args.use_test:
        print("WARNING: running on the TEST split. Use it for final reporting only, not for decisions.")

    sess = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])
    ds = UTKFace(subset)
    ages = np.linspace(age_mod.AGE_MIN, age_mod.AGE_MAX, args.frames)
    targets = [np.array([age_mod.normalize(float(a))], dtype=np.float32) for a in ages]

    rows = []
    for i in pick(ds, args.limit, args.seed):
        x, _, race = ds[i]
        image = x.unsqueeze(0).numpy()
        frames = np.concatenate([sess.run(["output"], {"image": image, "age": t})[0] for t in targets])
        step, jump, total = continuity(frames)
        static = total < EPS
        rows.append((ds.rows[i]["file"], int(ds.rows[i]["age"]) // 10 * 10, race, step, jump, total, static))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{Path(args.model).stem}_{subset}_per_image.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "decade", "race", "continuity_step", "continuity_jump", "total_change", "static"])
        w.writerows(rows)

    def summary(vals):
        v = np.array([r[3:7] for r in vals], dtype=float)
        jumps = v[:, 1][~np.isnan(v[:, 1])]
        jump = f"{np.median(jumps):8.2f}" if len(jumps) else f"{'nan':>8}"
        return f"{len(v):>5}{v[:, 0].mean():>9.4f}{jump}{v[:, 2].mean():>9.4f}{int(v[:, 3].sum()):>8}"

    groups = defaultdict(list)
    for r in rows:
        groups[(r[1], RACES[r[2]])].append(r)
    print(f"model {args.model}, split {subset}, {len(rows)} images, {args.frames} frames, seed {args.seed}")
    print("age: NOT MEASURED, identity: NOT MEASURED")
    print(f"{'decade':<7}{'race':<8}{'n':>5}{'step':>9}{'jump':>8}{'total':>9}{'static':>8}")
    # Print every cell, including empty ones, so missing groups stay visible.
    for decade in range(age_mod.AGE_MIN // 10 * 10, age_mod.AGE_MAX + 1, 10):
        for race in RACES:
            vals = groups.get((decade, race))
            if vals:
                print(f"{decade}s{'':<4}{race:<8}{summary(vals)}")
            else:
                print(f"{decade}s{'':<4}{race:<8}{0:>5}  no data in {subset}")
    print(f"{'all':<15}{summary(rows)}")
    print(f"wrote {out}")


if __name__ == "__main__":
    even = np.stack([np.full((3, 2, 2), k * 0.1) for k in range(5)])
    assert abs(continuity(even)[1] - 1) < 1e-6, "even steps -> jump ratio 1"
    jumpy = even.copy()
    jumpy[4] += 1
    assert continuity(jumpy)[1] > 5, "a big last step must show as a jump"
    still = np.zeros((5, 3, 2, 2))
    _, jump, total = continuity(still)
    assert np.isnan(jump) and total < EPS, "static output: jump undefined, total ~0"
    main()
