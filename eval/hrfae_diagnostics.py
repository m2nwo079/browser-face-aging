"""Diagnostics on the existing HRFAE-style candidate results (docs/model-plan.md 10-14).

Reads only files already written by the 10-13 selection run (val main set, --limit 10, 287 images,
15 frames) and the MiVOLO acceptance run on real val faces. Nothing is generated or re-evaluated.
These numbers do not change the 10-13 verdict (no checkpoint selected).

1. Slope ratio over the frames whose target lies in the training range 20-69 (the first 10 of
   15 frames, targets 20.0-64.4), next to the gate's 15-frame value (20-89).
2. Per-race reference slopes: MiVOLO predicted age on label age for real val faces of each race,
   over labels 20-89 and 20-69, and each race's slope ratio normalized by its own reference.
3. Median predicted age per target frame, per race, and the per-image slope over the
   extrapolated frames (targets 69.3-89) relative to the slope over the trained frames.

Usage: .venv/bin/python eval/hrfae_diagnostics.py
"""

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "eval/results"
ACCEPTANCE = RESULTS / "mivolo_acceptance_val.csv"
OUT = RESULTS / "hrfae_diagnostics.txt"
STEPS = [4000, 8000, 12000, 16000, 20000, 24000, 28000, 30000]
RACES = ["White", "Black", "Asian", "Indian", "Others"]
GROUPS = ["all"] + RACES
TRAIN_MAX = 69


def slope(x, y):
    return float(np.polyfit(np.asarray(x, float), np.asarray(y, float), 1)[0])


def references():
    """{(group, max_label): (slope, n)} from real val faces."""
    with open(ACCEPTANCE) as f:
        rows = list(csv.DictReader(f))
    refs = {}
    for group in GROUPS:
        for hi in (89, TRAIN_MAX):
            sub = [r for r in rows if (group == "all" or RACES[int(r["race"])] == group) and int(r["age"]) <= hi]
            refs[(group, hi)] = (slope([r["age"] for r in sub], [r["pred"] for r in sub]), len(sub))
    return refs, len(rows)


def per_image(step):
    """{file: (race name, [target ages], [predicted ages])} in frame order."""
    by = defaultdict(lambda: [None, [], []])
    with open(RESULTS / f"hrfae_kaggle_s{step:06d}_val_per_frame.csv") as f:
        for r in csv.DictReader(f):
            e = by[r["file"]]
            e[0] = RACES[int(r["race"])]
            e[1].append(float(r["target_age"]))
            e[2].append(float(r["pred_age"]))
    return by


def main():
    refs, n_acc = references()
    lines = ["HRFAE-style candidate diagnostics (docs/model-plan.md 10-14), val main set, --limit 10, 287 images",
             "Existing 10-13 result files only; the verdict (nothing selected) is unchanged.", ""]
    lines.append(f"Reference slopes, MiVOLO predicted on label age, real val faces ({ACCEPTANCE.name}, {n_acc} rows)")
    lines.append(f"{'group':8s} {'20-89 slope':>12s} {'n':>5s} {'20-69 slope':>12s} {'n':>5s}")
    for g in GROUPS:
        (s89, n89), (s69, n69) = refs[(g, 89)], refs[(g, TRAIN_MAX)]
        lines.append(f"{g:8s} {s89:12.4f} {n89:5d} {s69:12.4f} {n69:5d}")

    tables = {k: [] for k in ("gate", "d1_gate_ref", "d1_range_ref", "d2_89", "d2_69", "late")}
    medians = {}
    for step in STEPS:
        imgs = per_image(step)
        vals = defaultdict(lambda: defaultdict(list))
        by_target = defaultdict(lambda: defaultdict(list))
        for race, ages, pred in imgs.values():
            ages, pred = np.array(ages), np.array(pred)
            early = ages <= TRAIN_MAX
            s_all, s_early, s_late = slope(ages, pred), slope(ages[early], pred[early]), slope(ages[~early], pred[~early])
            for g in ("all", race):
                vals["gate"][g].append(s_all / refs[("all", 89)][0])
                vals["d1_gate_ref"][g].append(s_early / refs[("all", 89)][0])
                vals["d1_range_ref"][g].append(s_early / refs[("all", TRAIN_MAX)][0])
                vals["d2_89"][g].append(s_all / refs[(race, 89)][0])
                vals["d2_69"][g].append(s_early / refs[(race, TRAIN_MAX)][0])
                vals["late"][g].append(s_late / s_early if s_early else np.nan)
                for t, p in zip(ages, pred):
                    by_target[g][round(float(t), 1)].append(p)
        for k in tables:
            tables[k].append((step, {g: (float(np.nanmedian(vals[k][g])), len(vals[k][g])) for g in GROUPS}))
        medians[step] = {g: {t: float(np.median(v)) for t, v in sorted(by_target[g].items())} for g in GROUPS}

    titles = {
        "gate": "Gate value (15 frames, 20-89) / overall reference 20-89 (should equal 10-13)",
        "d1_gate_ref": "D1a: slope over trained frames (targets <= 69) / overall reference 20-89 (gate reference)",
        "d1_range_ref": "D1b: slope over trained frames (targets <= 69) / overall reference 20-69",
        "d2_89": "D2a: 15-frame slope / own-race reference 20-89",
        "d2_69": "D2b: trained-frame slope / own-race reference 20-69",
        "late": "D3b: per-image slope over extrapolated frames (69.3-89) / slope over trained frames (1 = no flattening)",
    }
    for k, title in titles.items():
        lines += ["", title, "median over images (n: all 287, per race as listed)", "step   " + "".join(f"{g:>9s}" for g in GROUPS)]
        for step, res in tables[k]:
            lines.append(f"{step:6d} " + "".join(f"{res[g][0]:9.3f}" for g in GROUPS))
        lines.append("n      " + "".join(f"{tables[k][0][1][g][1]:9d}" for g in GROUPS))

    lines += ["", "D3a: median predicted age (MiVOLO) per target frame, per race"]
    for step in STEPS:
        lines += ["", f"step {step}", "target " + "".join(f"{g:>9s}" for g in GROUPS)]
        for t in medians[step]["all"]:
            lines.append(f"{t:6.1f} " + "".join(f"{medians[step][g][t]:9.1f}" for g in GROUPS))
    text = "\n".join(lines) + "\n"
    OUT.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
