"""Sampling noise of the 10-24-2 real-face statistic (docs/model-plan.md 10-25). Report only; no verdict change.

Same 287 real faces as eval/artifact_check.py (val main set, harness pick(), seed 0, 10 per
decade x race cell). For blur and downup, reads each face with the regressor before and after the
transform and, per label decade 20s-60s, reports:
  - the median of the per-image paired differences (after - before), with a bootstrap 95% interval
  - the 10-24-2 rule statistic, median(after) - median(before), with a bootstrap 95% interval
Bootstrap: images resampled with replacement within the decade (pairs kept), 10,000 draws,
seed 0, percentile interval. Test is never used.

Usage: .venv/bin/python eval/transform_noise.py [--regressor CKPT]   (default: the augmented 10-24 regressor)
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ml"))
sys.path.insert(0, str(ROOT / "eval"))
from age_regressor import AgeRegressor, blur, downup  # noqa: E402
from data import UTKFace  # noqa: E402
from harness import pick, read_list  # noqa: E402
from hrfae_train import sha256  # noqa: E402

DECADES = [20, 30, 40, 50, 60]
DRAWS, SEED = 10000, 0


def interval(values):
    return np.percentile(values, [2.5, 97.5])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--regressor", default=str(ROOT / "ml/outputs/age_regressor_aug/best.pt"))
    args = parser.parse_args()
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    reg = AgeRegressor(pretrained=False)
    reg.load_state_dict(torch.load(args.regressor, map_location="cpu", weights_only=True)["model"])
    reg = reg.eval().to(dev)

    ds = UTKFace("val", exclude=read_list(ROOT / "eval/lists/main_exclusions.csv", "val"))
    idx = pick(ds, 10, 0)
    x = torch.stack([ds[i][0] for i in idx])
    labels = np.array([int(ds.rows[i]["age"]) for i in idx]) // 10 * 10
    with torch.no_grad():
        read = {name: reg(t(x).to(dev)).cpu().numpy() for name, t in
                [("plain", lambda v: v), ("blur", blur), ("downup", downup)]}

    rng = np.random.default_rng(SEED)
    print(f"regressor {args.regressor} sha256 {sha256(args.regressor)}, {len(idx)} real faces, "
          f"bootstrap {DRAWS} draws, seed {SEED}")
    print(f"{'transform':9} {'decade':>6} {'n':>4} {'median paired diff [95% CI]':>32} {'rule stat [95% CI]':>28}")
    for name in ("blur", "downup"):
        for d in DECADES:
            sel = np.flatnonzero(labels == d)
            before, after = read["plain"][sel], read[name][sel]
            draws = rng.integers(0, len(sel), size=(DRAWS, len(sel)))
            paired = np.median(after[draws] - before[draws], axis=1)
            rule = np.median(after[draws], axis=1) - np.median(before[draws], axis=1)
            lo, hi = interval(paired)
            rlo, rhi = interval(rule)
            print(f"{name:9} {d:>5}s {len(sel):>4} {np.median(after - before):+9.2f} [{lo:+6.2f}, {hi:+6.2f}]"
                  f"           {np.median(after) - np.median(before):+6.2f} [{rlo:+6.2f}, {rhi:+6.2f}]")


if __name__ == "__main__":
    main()
