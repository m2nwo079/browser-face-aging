"""Follow-ups to the duplicate check (docs/model-plan.md 7-4), reusing the embeddings that
eval/duplicate_check.py cached in eval/results/duplicates/embeddings_det128.npz.

Modes:
  --bands     stratified review sample of cross-split pairs by ArcFace cosine band
              (BANDS, SAMPLE_PER_BAND per band, seed SEED; all pairs if a band is smaller).
              Side-by-side PNGs and a CSV with an empty label column, under
              eval/results/duplicates/band_review/ (not committed).
  --counts    how many exact duplicates each completed measurement included.
              Near duplicates are not counted until the band rule is set (7-4).

Usage:
  .venv/bin/python eval/duplicate_followup.py --bands
  .venv/bin/python eval/duplicate_followup.py --counts
"""

import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))
import dlib_reproduce as dr  # noqa: E402
import duplicate_check as dc  # noqa: E402

BANDS = [(0.99, None), (0.9, 0.99), (0.8, 0.9), (0.7, 0.8), (0.5, 0.7)]
SAMPLE_PER_BAND = 30
SEED = 0


def load_rows():
    with open(dc.SPLIT_CSV) as f:
        return list(csv.DictReader(f))


def cross_split_pairs(rows):
    """Cross-split pairs at cosine >= 0.5 from the cached embeddings, as (i, j, cos)."""
    data = np.load(dc.OUT / "embeddings_det128.npz")
    assert list(data["files"]) == [r["file"] for r in rows], "embedding cache does not match the split CSV"
    emb = data["emb"]
    found = ~np.isnan(emb).any(axis=1)
    e = np.where(found[:, None], emb, 0)
    e = e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-12)
    pairs = []
    for i0 in range(0, len(rows), 1000):
        sims = e[i0:i0 + 1000] @ e.T
        for a, b in zip(*np.nonzero(sims >= 0.5)):
            a = int(a) + i0
            b = int(b)
            if a < b and found[a] and found[b] and rows[a]["subset"] != rows[b]["subset"]:
                pairs.append((a, b, float(sims[a - i0, b])))
    return pairs


def exact_pairs(rows):
    groups = defaultdict(list)
    for n, r in enumerate(rows):
        groups[dc.pixel_hash(dc.DATA_DIR / r["file"])].append(n)
    return {(i, j) for g in groups.values() if len(g) > 1 for i, j in combinations(sorted(g), 2)}


def bands():
    rows = load_rows()
    pairs = sorted(cross_split_pairs(rows))
    exact = exact_pairs(rows)
    rng = random.Random(SEED)
    chosen = []
    print(f"cross-split pairs at cosine >= 0.5: {len(pairs)}; sample {SAMPLE_PER_BAND} per band, seed {SEED}")
    for lo, hi in BANDS:
        band = [p for p in pairs if p[2] >= lo and (hi is None or p[2] < hi)]
        pick = band if len(band) <= SAMPLE_PER_BAND else rng.sample(band, SAMPLE_PER_BAND)
        name = f">= {lo}" if hi is None else f"{lo}-{hi}"
        n_exact = sum((i, j) in exact for i, j, _ in pick)
        print(f"  band {name:<9} pairs {len(band):>6}  sampled {len(pick):>3}  exact pixel matches in sample {n_exact}")
        chosen += [(i, j, c, (i, j) in exact) for i, j, c in sorted(pick, key=lambda p: -p[2])]
    out = dc.OUT / "band_review"
    dc.write_review(chosen, rows, out, "band_review.csv")
    print(f"wrote {len(chosen)} pairs to {out / 'pairs'} and {out / 'band_review.csv'}")


def counts():
    rows = load_rows()
    exact = exact_pairs(rows)
    by_file = {r["file"]: n for n, r in enumerate(rows)}
    partner = defaultdict(set)
    for i, j in exact:
        partner[i].add(j)
        partner[j].add(i)
    val, train = dr.val_rows(), [r for r in rows if r["subset"] == "train"]
    seed0 = dr.sample(val, 20, 0)
    seed0_files = {r["file"] for r in seed0}
    seed1 = dr.sample(val, 20, 1, exclude=seed0_files)
    empty = {(40, "Asian"), (40, "Others"), (50, "Asian"), (50, "Others"), (60, "Asian"), (60, "Black"),
             (60, "Indian"), (60, "Others"), (70, "Asian"), (70, "Black"), (70, "Indian"), (80, "Asian"),
             (80, "Black"), (80, "Indian")}
    supplement = [r for r in seed0 if (int(r["age"]) // 10 * 10, dr.RACES[int(r["race"])]) in empty]
    t10 = dr.sample(train, 100, 10)
    t11 = dr.sample(train, 20, 11, exclude={r["file"] for r in t10})
    t12 = dr.sample(train, 20, 12, exclude={r["file"] for r in t10} | {r["file"] for r in t11})
    manifest = json.loads((ROOT / "eval/results/parity/inputs/manifest.json").read_text())
    arc_idx = sorted(random.Random(20).sample(range(len(val)), 30))
    sets = [
        ("4-6-1 MiVOLO acceptance (all val)", [r["file"] for r in val]),
        ("4-7-5 impostor baseline (all val)", [r["file"] for r in val]),
        ("6-3-5 alignment S0 (val seed 0 drawn)", [r["file"] for r in seed0]),
        ("6-6-3 alignment S3 judgement (val seed 1 drawn)", [r["file"] for r in seed1]),
        ("6-6-5 supplementary 14 cells (val seed 0 subset)", [r["file"] for r in supplement]),
        ("6-5 / 6-5-6 parity (30 val originals)", [m["source"] for m in manifest]),
        ("4-7-3 ArcFace parity (val seed 20, 30)", [val[i]["file"] for i in arc_idx]),
        ("6-3-8 template (train seed 10)", [r["file"] for r in t10]),
        ("6-3-8 selection (train seed 11)", [r["file"] for r in t11]),
        ("6-3-8 confirmation (train seed 12)", [r["file"] for r in t12]),
    ]
    print("exact duplicates (same decoded pixels) included in completed measurements")
    print(f"{'measurement':<52}{'images':>7}{'w/ train dup':>13}{'w/ any dup':>11}{'pairs inside':>13}")
    for name, files in sets:
        idx = [by_file[f] for f in files]
        inside = set(idx)
        with_train = sum(any(rows[p]["subset"] == "train" and p != n for p in partner[n]) for n in idx)
        with_any = sum(bool(partner[n]) for n in idx)
        pairs_inside = sum(1 for i, j in exact if i in inside and j in inside)
        print(f"{name:<52}{len(idx):>7}{with_train:>13}{with_any:>11}{pairs_inside:>13}")
    print("'w/ train dup' for train sets counts other train images with the same pixels.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--bands", action="store_true")
    g.add_argument("--counts", action="store_true")
    a = p.parse_args()
    bands() if a.bands else counts()
