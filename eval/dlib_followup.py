"""Follow-up analyses after the 6-3-0 run (docs/model-plan.md 6-3-0, 6-3-2).

Reuses eval/dlib_reproduce.py unchanged. Modes:
  --signed      recompute the judged pairs of both 6-3-0 samples and report signed
                residual statistics (dx, dy, rotation, log scale). Checks that the
                recomputed translation magnitude matches the saved CSV.
  --sidebyside  save (official chip | dlib reproduction) images for the 10 pairs with
                the largest d1 across both samples, into eval/results/alignment/.
  --delta-geo   6-3-2 calibration on val seed 2 (disjoint from seeds 0 and 4):
                S_ref = SSIM(dlib, official); the dlib chip is warped by the 6-3-1
                median limits (2 px, 1 deg, 2 %) and delta = S_ref - SSIM(warped, official).

Usage: .venv/bin/python eval/dlib_followup.py --signed | --sidebyside | --delta-geo
"""

import argparse
import csv
import math
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dlib_reproduce as dr  # noqa: E402

COMBO = (68, 200, 0.2)
SAMPLES = {
    "search_seed0": dr.OUT_DIR / "dlib_search_seed0_lm68_s200_p0.2.csv",
    "confirm_seed4": dr.OUT_DIR / "dlib_confirm_seed4_lm68_s200_p0.2.csv",
}
# 6-3-1 median limits applied together: 2 px translation (diagonal), +1 deg, +2 % scale.
GEO_LIMIT = (math.sqrt(2), math.sqrt(2), 1.0, 2.0)


def best_match(rep, name):
    """Same correspondence logic as dlib_reproduce.run_combo, for one judged file."""
    official = dr.load_rgb(dr.CHIP_DIR / name)
    ref = dr.gray(official)
    cands = []
    for chip in rep.chips(dr.load_rgb(dr.wild_path(name)), *COMBO):
        w, _ = dr.register(ref, dr.gray(chip))
        if w is not None:
            t = dr.decompose(w)
            cands.append((dr.residual_d(*t), t, chip))
    cands.sort(key=lambda c: c[0])
    return official, cands


def read_rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def signed():
    rep = dr.Reproducer()
    for label, path in SAMPLES.items():
        vals, mismatch = [], 0
        for r in read_rows(path):
            _, cands = best_match(rep, r["file"])
            d1, (dx, dy, rot, sc), _ = cands[0]
            if abs(math.hypot(dx, dy) - float(r["translation_px"])) > 1e-3:
                mismatch += 1
            vals.append((dx, dy, rot, math.log(1 + sc / 100) * 100))
        v = np.array(vals)
        print(f"[{label}] n {len(v)}, recomputed translation differs from CSV in {mismatch} pairs")
        for i, name in enumerate(["dx px", "dy px", "rotation deg", "log scale x100"]):
            col = v[:, i]
            pos = (col > 0).mean() * 100
            print(f"  {name:<15} mean {col.mean():+.4f}  median {np.median(col):+.4f}  sd {col.std():.4f}  positive {pos:.0f}%")


def sidebyside():
    rows = []
    for label, path in SAMPLES.items():
        rows += [(float(r["d1"]), label, r["file"]) for r in read_rows(path)]
    rows.sort(reverse=True)
    rep = dr.Reproducer()
    out_dir = dr.OUT_DIR / "largest_d1"
    out_dir.mkdir(parents=True, exist_ok=True)
    for rank, (d1, label, name) in enumerate(rows[:10], 1):
        official, cands = best_match(rep, name)
        pair = np.concatenate([official, np.full((dr.SIZE, 4, 3), 255, np.uint8), cands[0][2]], axis=1)
        out = out_dir / f"{rank:02d}_d1_{d1:.1f}_{label}_{name.replace('.chip.jpg', '')}.png"
        cv2.imwrite(str(out), cv2.cvtColor(pair, cv2.COLOR_RGB2BGR))
        print(f"{rank:2d}  d1 {d1:6.2f}  faces {len(cands)}  {label}  {name}")
    print(f"saved to {out_dir} (left: official chip, right: dlib reproduction)")


def delta_geo():
    rows = dr.val_rows()
    taken = {r["file"] for s in (0, 4) for r in dr.sample(rows, 20, s)}
    picks = dr.sample(rows, 20, 2, exclude=taken)
    rep = dr.Reproducer()
    m = dr.similarity(*GEO_LIMIT)
    s_ref, deltas, skipped = [], [], 0
    for r in picks:
        if dr.wild_path(r["file"]) is None:
            skipped += 1
            continue
        official, cands = best_match(rep, r["file"])
        if not cands or (len(cands) > 1 and not (cands[1][0] >= dr.SEP_ABS and cands[1][0] >= dr.SEP_RATIO * cands[0][0])):
            skipped += 1
            continue
        chip = cands[0][2]
        warped = cv2.warpAffine(chip, m, (dr.SIZE, dr.SIZE), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        s = dr.ssim128(chip, official)
        s_ref.append(s)
        deltas.append(s - dr.ssim128(warped, official))
    s_ref, deltas = np.array(s_ref), np.array(deltas)
    print(f"delta_geo calibration: val seed 2, {len(picks)} sampled, {len(deltas)} used, {skipped} skipped")
    print(f"  geometric limit applied: translation (1.414, 1.414) px = 2 px, rotation +1 deg, scale +2 %")
    print(f"  S_ref median {np.median(s_ref):.4f}")
    print(f"  delta per image: median {np.median(deltas):.4f}  p5 {np.percentile(deltas, 5):.4f}  p95 {np.percentile(deltas, 95):.4f}")
    print(f"  delta_geo (median) = {np.median(deltas):.4f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--signed", action="store_true")
    g.add_argument("--sidebyside", action="store_true")
    g.add_argument("--delta-geo", action="store_true")
    a = p.parse_args()
    signed() if a.signed else sidebyside() if a.sidebyside else delta_geo()
