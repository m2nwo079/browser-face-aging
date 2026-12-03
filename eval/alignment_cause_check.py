"""6-3-6 cause check (diagnostic only, no judgement): does our 6-3 residual follow the
official chip's own eye deviation from the template?

Our two-eye crop pins MediaPipe eyes exactly to the template T. If the official chip has
its eyes at E, the registration warp (official coords -> our coords) should be close to
the similarity E -> T. Reads the 6-3-5 per-pair CSV written by eval/alignment_check.py.

Usage: .venv/bin/python eval/alignment_cause_check.py
"""

import csv
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import align  # noqa: E402
import dlib_reproduce as dr  # noqa: E402

T_L = np.array(align.CONFIG["template_left_eye"])
T_R = np.array(align.CONFIG["template_right_eye"])
CSV_6_3 = dr.OUT_DIR / "alignment_check_6-3.csv"


def sim_matrix(src_l, src_r, dst_l, dst_r):
    """2x3 similarity mapping two source points onto two destination points (index coords)."""
    src_l, src_r, dst_l, dst_r = (p - 0.5 for p in (src_l, src_r, dst_l, dst_r))
    z = complex(*(dst_r - dst_l)) / complex(*(src_r - src_l))
    a, b = z.real, z.imag
    tx = dst_l[0] - (a * src_l[0] - b * src_l[1])
    ty = dst_l[1] - (b * src_l[0] + a * src_l[1])
    return np.array([[a, -b, tx], [b, a, ty]])


def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return np.corrcoef(rx, ry)[0, 1]


def main():
    rows = list(csv.DictReader(open(CSV_6_3)))
    lm = align.make_landmarker()
    t, rot, sc, pt, prot, psc, dev = [], [], [], [], [], [], []
    missing = 0
    for r in rows:
        pts = align.detect(lm, dr.load_rgb(dr.CHIP_DIR / r["file"]))
        if pts is None:
            missing += 1
            continue
        e_l, e_r = align.eye_centers(pts)
        dx, dy, prt, psc_ = dr.decompose(sim_matrix(e_l, e_r, T_L, T_R))
        t.append(float(r["translation_px"]))
        rot.append(float(r["rotation_deg"]))
        sc.append(float(r["scale_pct"]))
        pt.append(math.hypot(dx, dy))
        prot.append(prt)
        psc.append(psc_)
        dev.append((np.linalg.norm(e_l - T_L) + np.linalg.norm(e_r - T_R)) / 2)
    t, rot, sc, pt, prot, psc, dev = map(np.array, (t, rot, sc, pt, prot, psc, dev))
    print(f"pairs {len(rows)}, official chip without MediaPipe face {missing}, used {len(t)}")
    print(f"official-chip eye deviation from template (mean of both eyes, px): median {np.median(dev):.3f}  p95 {np.percentile(dev, 95):.3f}")
    print("\npredicted (from official eye deviation) vs measured residual")
    for name, m, p in (("rotation_deg (signed)", rot, prot), ("scale_pct (signed)", sc, psc)):
        left = m - p
        print(f"  {name:<22} pearson {np.corrcoef(m, p)[0, 1]:.3f}  spearman {spearman(m, p):.3f}  "
              f"slope {np.polyfit(p, m, 1)[0]:.3f}  |measured| median {np.median(np.abs(m)):.3f}  "
              f"|measured - predicted| median {np.median(np.abs(left)):.3f}")
    print(f"  {'translation_px (mag.)':<22} pearson {np.corrcoef(t, pt)[0, 1]:.3f}  spearman {spearman(t, pt):.3f}  "
          f"|measured| median {np.median(t):.3f}  predicted median {np.median(pt):.3f}")
    print(f"  {'translation vs eye dev':<22} pearson {np.corrcoef(t, dev)[0, 1]:.3f}  spearman {spearman(t, dev):.3f}")
    # What 6-3-1 would see if the predicted part were removed (signed parts only, not a judgement).
    print("\nif the eye-deviation part were removed (diagnostic, rotation and scale only):")
    for name, m, p in (("rotation_deg", rot, prot), ("scale_pct", sc, psc)):
        left = np.abs(m - p)
        print(f"  {name:<12} median {np.median(left):.3f}  p95 {np.percentile(left, 95):.3f}")


if __name__ == "__main__":
    main()
