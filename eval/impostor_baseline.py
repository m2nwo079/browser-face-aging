"""Per-race impostor baseline for identity scores (docs/model-plan.md 4-7, approved 4-7-1).

Cosine similarity between different val originals in the same decade x race cell, through
the same 128 px ArcFace path the harness uses for generated faces (ml/data.py 128 px ->
BGR uint8 -> eval/arcface.py). No generator output is used.

UTKFace has no identity labels: "different image = different person" is an assumption.
So the max and the number of pairs at or above HIGH_PAIR are reported, and the highest
pairs per race are written to a CSV (not committed) for optional human review.
HIGH_PAIR = 0.5 was fixed before the first run for reporting only; it is not a verified
same-person threshold.

Read identity scores of a generator against the same cell of this baseline only, never
against another race.

Usage: .venv/bin/python eval/impostor_baseline.py
"""

import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ml"))
sys.path.insert(0, str(ROOT / "eval"))
import age as age_mod  # noqa: E402
from arcface import ArcFace, to_bgr_uint8  # noqa: E402
from data import UTKFace  # noqa: E402
from harness import ALIGN_LOW_CONF, MIN_N, RACES  # noqa: E402

OUT = ROOT / "eval/results/impostor_baseline"
HIGH_PAIR = 0.5
TOP_PAIRS_PER_RACE = 20


def pair_sims(emb):
    """Upper-triangle cosine similarities and index pairs of L2-normalized embeddings."""
    iu = np.triu_indices(len(emb), 1)
    return (emb @ emb.T)[iu], iu


def stats(s):
    return (f"{len(s):>7}{np.median(s):>8.3f}{np.percentile(s, 95):>8.3f}{np.percentile(s, 99):>8.3f}"
            f"{s.max():>8.3f}{int((s >= HIGH_PAIR).sum()):>6}")


def main():
    ds = UTKFace("val")
    model = ArcFace()
    cells = defaultdict(list)
    undetected = defaultdict(int)
    for i in range(len(ds)):
        x, _, race = ds[i]
        key = (int(ds.rows[i]["age"]) // 10 * 10, RACES[race])
        emb, _, _ = model.embed(to_bgr_uint8(x.numpy()))
        if emb is None:
            undetected[key] += 1
            continue
        cells[key].append((ds.rows[i]["file"], emb / np.linalg.norm(emb)))

    print("impostor baseline: ArcFace buffalo_l cosine between different val originals in the same decade x race")
    print(f"128 px path as in the harness; {len(ds)} val images; summaries need >= {MIN_N} detected images")
    print(f"high = pairs with cosine >= {HIGH_PAIR} (reporting only, not a same-person threshold)")
    header = f"{'imgs':>5}{'undet':>6}{'pairs':>7}{'median':>8}{'p95':>8}{'p99':>8}{'max':>8}{'high':>6}"
    print(f"{'decade':<7}{'race':<8}{header}")
    by_race_sims = defaultdict(list)
    top = defaultdict(list)
    rows = []
    for decade in range(age_mod.AGE_MIN // 10 * 10, age_mod.AGE_MAX + 1, 10):
        for race in RACES:
            key = (decade, race)
            items = cells.get(key, [])
            n_img = len(items) + undetected[key]
            mark = "  [alignment low confidence]" if key in ALIGN_LOW_CONF else ""
            head = f"{decade}s{'':<4}{race:<8}{n_img:>5}{undetected[key]:>6}"
            if len(items) >= 2:
                emb = np.stack([e for _, e in items])
                sims, (ia, ib) = pair_sims(emb)
                by_race_sims[race].append(sims)
                order = np.argsort(-sims)[:TOP_PAIRS_PER_RACE]
                top[race] += [(float(sims[k]), decade, items[ia[k]][0], items[ib[k]][0]) for k in order]
            if len(items) < MIN_N:
                print(f"{head}  detected {len(items)} < {MIN_N}, not summarized{mark}")
                rows.append([decade, race, n_img, undetected[key], len(items), "", "", "", "", "", ""])
                continue
            print(f"{head}{stats(sims)}{mark}")
            rows.append([decade, race, n_img, undetected[key], len(items), len(sims), f"{np.median(sims):.4f}",
                         f"{np.percentile(sims, 95):.4f}", f"{np.percentile(sims, 99):.4f}", f"{sims.max():.4f}",
                         int((sims >= HIGH_PAIR).sum())])

    print("\nper race, pooled over all within-cell pairs (every cell with >= 2 detected images)")
    print(f"{'race':<15}{'imgs':>5}{'undet':>6}{'pairs':>7}{'median':>8}{'p95':>8}{'p99':>8}{'max':>8}{'high':>6}")
    for race in RACES:
        n_img = sum(len(v) for (d, r), v in cells.items() if r == race) + sum(n for (d, r), n in undetected.items() if r == race)
        und = sum(n for (d, r), n in undetected.items() if r == race)
        note = "  (main audience, always reported separately)" if race == "Asian" else ""
        sims = np.concatenate(by_race_sims[race]) if by_race_sims[race] else np.array([])
        if n_img - und < MIN_N or not len(sims):
            print(f"{race:<15}{n_img:>5}{und:>6}  not summarized{note}")
        else:
            print(f"{race:<15}{n_img:>5}{und:>6}{stats(sims)}{note}")
    total_und = sum(undetected.values())
    print(f"\nundetected val originals: {total_und} of {len(ds)}")

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "cells.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["decade", "race", "images", "undetected", "detected", "pairs", "median", "p95", "p99", "max", "high_pairs"])
        w.writerows(rows)
    with open(OUT / "top_pairs.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["race", "decade", "cosine", "file_a", "file_b"])
        for race in RACES:
            for sim, decade, a, b in sorted(top[race], reverse=True)[:TOP_PAIRS_PER_RACE]:
                w.writerow([race, decade, f"{sim:.4f}", a, b])
    print(f"wrote {OUT / 'cells.csv'} and {OUT / 'top_pairs.csv'}")


if __name__ == "__main__":
    main()
