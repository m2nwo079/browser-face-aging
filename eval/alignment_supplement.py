"""6-6-4 supplementary S3 measurement for the 14 cells that were empty in the val seed 1
judgement sample (docs/model-plan.md 6-6-3, 6-6-4). Reporting only, not a judgement.

Sample: every val seed 0 file in those 14 cells (all val images of those cells).
Measurement: eval/alignment_check.measure (current pipeline, S3).
Rule fixed before measuring: a cell whose translation, rotation or scale median exceeds the
6-3-1 median limit is marked "alignment low confidence". n is printed next to every value.
For comparison, the earlier two-eye (S0) results for the same files come from the 6-3-5 CSV.

Usage: .venv/bin/python eval/alignment_supplement.py
"""

import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import alignment_check as ac  # noqa: E402
import dlib_reproduce as dr  # noqa: E402

EMPTY_CELLS = [
    (40, "Asian"), (40, "Others"), (50, "Asian"), (50, "Others"),
    (60, "Asian"), (60, "Black"), (60, "Indian"), (60, "Others"),
    (70, "Asian"), (70, "Black"), (70, "Indian"),
    (80, "Asian"), (80, "Black"), (80, "Indian"),
]
S0_CSV = dr.OUT_DIR / "alignment_check_6-3.csv"
MEDIAN_LIMITS = (ac.GEO["translation_px"][0], ac.GEO["rotation_deg"][0], ac.GEO["scale_pct"][0])


def cell(r):
    return int(r["age"]) // 10 * 10, dr.RACES[int(r["race"])]


def summary(t, rot, sc, age_diff):
    """Medians and p95 of translation, |rotation|, |scale|, and age diff means."""
    t, rot, sc, d = np.array(t), np.abs(rot), np.abs(sc), np.array(age_diff)
    meds = (np.median(t), np.median(rot), np.median(sc))
    text = (f"translation px {meds[0]:.3f} / {np.percentile(t, 95):.3f}  "
            f"|rotation| deg {meds[1]:.3f} / {np.percentile(rot, 95):.3f}  "
            f"|scale| % {meds[2]:.3f} / {np.percentile(sc, 95):.3f}  "
            f"age |diff| {np.abs(d).mean():.3f} signed {d.mean():+.3f}")
    return meds, text


def main():
    val = dr.val_rows()
    seed0_picks = dr.sample(val, 20, 0)
    seed1 = dr.sample(val, 20, 1, exclude={r["file"] for r in seed0_picks})
    # The fixed list must be exactly the cells with no seed 1 file.
    empty = sorted({cell(r) for r in val} - {cell(r) for r in seed1})
    assert empty == sorted(EMPTY_CELLS), empty
    picks = [r for r in seed0_picks if cell(r) in EMPTY_CELLS]
    # Every val image of these cells is in the seed 0 sample.
    assert len(picks) == sum(cell(r) in EMPTY_CELLS for r in val), "cell not fully covered by seed 0"

    rows, excluded = ac.measure(picks)
    s0 = {r["file"]: r for r in csv.DictReader(open(S0_CSV))}

    print("6-6-4 supplementary measurement (reporting only, not a judgement): S3 on the 14 cells empty in val seed 1")
    print(f"sample: val seed 0 files in those cells: {len(picks)} drawn, {len(rows)} measured with S3")
    drawn = Counter(cell(r) for r in picks)
    measured = Counter(r["key"] for r in rows)
    print("  per cell (measured / drawn): " + ", ".join(f"{d}s {x}: {measured[(d, x)]}/{n}" for (d, x), n in sorted(drawn.items())))
    for reason, cells in excluded.items():
        print(f"  excluded ({reason}): {sum(cells.values())}  " + ", ".join(f"{d}s {x}: {n}" for (d, x), n in sorted(cells.items())))
    print(f"  median limits for the low-confidence rule: translation {MEDIAN_LIMITS[0]} px, rotation {MEDIAN_LIMITS[1]} deg, scale {MEDIAN_LIMITS[2]} %")
    print("  values: median / p95; S0 = earlier two-eye pipeline on the same files (6-3-5 CSV), n given separately")

    by_cell = defaultdict(list)
    for r in rows:
        by_cell[r["key"]].append(r)
    low = []
    print("\nPer cell:")
    for key in sorted(EMPTY_CELLS):
        d, race = key
        rs = by_cell[key]
        if not rs:
            print(f"  {d}s {race:<7} S3 n   0  (nothing measured)")
            continue
        meds, text = summary([r["t"] for r in rs], [r["rot"] for r in rs], [r["sc"] for r in rs],
                             [r["age_ours"] - r["age_official"] for r in rs])
        flag = any(m > lim for m, lim in zip(meds, MEDIAN_LIMITS))
        if flag:
            low.append(key)
        print(f"  {d}s {race:<7} S3 n {len(rs):>3}  {text}{'  ALIGNMENT LOW CONFIDENCE' if flag else ''}")
        old = [s0[r["file"]] for r in rs if r["file"] in s0]
        if old:
            _, text0 = summary([float(o["translation_px"]) for o in old], [float(o["rotation_deg"]) for o in old],
                               [float(o["scale_pct"]) for o in old],
                               [float(o["age_ours"]) - float(o["age_official"]) for o in old])
            print(f"  {'':11} S0 n {len(old):>3}  {text0}")
        else:
            print(f"  {'':11} S0 n   0  (not in the 6-3-5 CSV)")

    print("\nAll 14 cells together:")
    _, text = summary([r["t"] for r in rows], [r["rot"] for r in rows], [r["sc"] for r in rows],
                      [r["age_ours"] - r["age_official"] for r in rows])
    print(f"  S3 n {len(rows):>3}  {text}")
    old = [s0[r["file"]] for r in rows if r["file"] in s0]
    _, text0 = summary([float(o["translation_px"]) for o in old], [float(o["rotation_deg"]) for o in old],
                       [float(o["scale_pct"]) for o in old], [float(o["age_ours"]) - float(o["age_official"]) for o in old])
    print(f"  S0 n {len(old):>3}  {text0}")

    print("\nalignment low confidence cells: " + (", ".join(f"{d}s {x} (n {measured[(d, x)]})" for d, x in low) if low else "none"))

    out = dr.OUT_DIR / "alignment_supplement_14cells.csv"
    with open(out, "w") as f:
        f.write("file,decade,race,translation_px,rotation_deg,scale_pct,ssim,s_ref,age_ours,age_official\n")
        for r in rows:
            s_ref = "" if r["s_ref"] is None else f"{r['s_ref']:.4f}"
            f.write(f"{r['file']},{r['key'][0]},{r['key'][1]},{r['t']:.4f},{r['rot']:.4f},{r['sc']:.4f},"
                    f"{r['ssim']:.4f},{s_ref},{r['age_ours']:.3f},{r['age_official']:.3f}\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
