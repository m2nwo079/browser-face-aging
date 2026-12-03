"""Duplicate check across the train / val / test split (docs/model-plan.md 7-1).

Exact duplicates: SHA-256 of the decoded RGB pixels of the aligned chips.
Near duplicates: ArcFace (buffalo_l, eval/arcface.py) cosine >= NEAR over all pairs,
regardless of cell or split. Embeddings use the 128 px path with the 128 detector size
only (7-1); a fixed sample is also run through the default path to confirm identity.

Also writes the review set for the impostor baseline (7-1): every within-cell val pair at
cosine >= 0.5, and checks that its per-cell counts match eval/results/impostor_baseline/cells.csv.

Review outputs (never committed, eval/results/): side-by-side PNGs and CSVs with an empty
label column (same photo / same person / different person) for the planning owner.

Usage: .venv/bin/python eval/duplicate_check.py [--limit N]   (--limit: smoke test on the first N
rows, outputs under eval/results/duplicates_smoke/, not a result)
"""

import argparse
import csv
import hashlib
import random
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ml"))
sys.path.insert(0, str(ROOT / "eval"))
import arcface  # noqa: E402
from data import DATA_DIR, SPLIT_CSV, UTKFace  # noqa: E402

OUT = ROOT / "eval/results/duplicates"
REVIEW_IMPOSTOR = ROOT / "eval/results/impostor_review"
IMPOSTOR_CELLS = ROOT / "eval/results/impostor_baseline/cells.csv"
RACES = ["White", "Black", "Asian", "Indian", "Others"]
SPLITS = ["train", "val", "test"]
NEAR = 0.5
IMPOSTOR_HIGH = 0.5
MAX_REVIEW_PAIRS = 3000
CHECK_N, CHECK_SEED = 200, 0
LABELS = "same photo / same person / different person"


def pixel_hash(path):
    return hashlib.sha256(np.asarray(Image.open(path).convert("RGB")).tobytes()).hexdigest()


def side_by_side(file_a, file_b, out_path):
    a = Image.open(DATA_DIR / file_a).convert("RGB")
    b = Image.open(DATA_DIR / file_b).convert("RGB")
    canvas = Image.new("RGB", (a.width + b.width + 10, max(a.height, b.height)), "white")
    canvas.paste(a, (0, 0))
    canvas.paste(b, (a.width + 10, 0))
    canvas.save(out_path)


def split_pair(sa, sb):
    return sa if sa == sb else "-".join(sorted((sa, sb), key=SPLITS.index))


def write_review(pairs, rows, out_dir, name):
    """pairs: list of (i, j, cosine, exact). Saves PNGs and a CSV with an empty label column."""
    img_dir = out_dir / "pairs"
    img_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / name, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pair_id", "image", "file_a", "split_a", "age_a", "race_a", "file_b", "split_b", "age_b",
                    "race_b", "cosine", "exact_pixel_match", f"label ({LABELS})"])
        for k, (i, j, cos, exact) in enumerate(pairs):
            img = img_dir / f"{k:05d}.png"
            side_by_side(rows[i]["file"], rows[j]["file"], img)
            ra, rb = rows[i], rows[j]
            w.writerow([k, img.relative_to(ROOT), ra["file"], ra["subset"], ra["age"], RACES[int(ra["race"])],
                        rb["file"], rb["subset"], rb["age"], RACES[int(rb["race"])], f"{cos:.4f}", int(exact), ""])


def main():
    global OUT, REVIEW_IMPOSTOR
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    with open(SPLIT_CSV) as f:
        rows = list(csv.DictReader(f))
    if args.limit:
        rows = rows[: args.limit]
        OUT = ROOT / "eval/results/duplicates_smoke"
        REVIEW_IMPOSTOR = OUT / "impostor_review"
        print(f"SMOKE TEST on the first {len(rows)} rows. Not a result.")
    print(f"duplicate check over {len(rows)} images: " + ", ".join(f"{s} {sum(r['subset'] == s for r in rows)}" for s in SPLITS))

    # Same image order and tensors as ml/data.py, per split.
    # Every image of every split, including train duplicates the training loader drops.
    datasets = {s: UTKFace(s, exclude=set()) for s in SPLITS}
    index = {}
    for s, ds in datasets.items():
        for k, r in enumerate(ds.rows):
            index[r["file"]] = (s, k)

    hashes = [pixel_hash(DATA_DIR / r["file"]) for r in rows]

    OUT.mkdir(parents=True, exist_ok=True)
    cache = OUT / "embeddings_det128.npz"
    if cache.exists() and list(np.load(cache)["files"]) == [r["file"] for r in rows]:
        emb = np.load(cache)["emb"]
        print(f"reused {cache}")
    else:
        model = arcface.ArcFace()
        default_sizes = arcface.DET_SIZES
        arcface.DET_SIZES = ((128, 128),)
        emb = np.full((len(rows), 512), np.nan, np.float32)
        for n, r in enumerate(rows):
            s, k = index[r["file"]]
            e, _, _ = model.embed(arcface.to_bgr_uint8(datasets[s][k][0].numpy()))
            if e is not None:
                emb[n] = e
        # Identity check of the faster path on a fixed sample through the default path.
        arcface.DET_SIZES = default_sizes
        same = 0
        sample = random.Random(CHECK_SEED).sample(range(len(rows)), min(CHECK_N, len(rows)))
        for n in sample:
            s, k = index[rows[n]["file"]]
            e, _, _ = model.embed(arcface.to_bgr_uint8(datasets[s][k][0].numpy()))
            same += (e is None and np.isnan(emb[n]).all()) or (e is not None and np.array_equal(e, emb[n]))
        print(f"path check: {same} of {len(sample)} sampled embeddings identical to the default detector sizes")
        np.savez(cache, files=[r["file"] for r in rows], emb=emb)

    found = ~np.isnan(emb).any(axis=1)
    print("undetected faces: " + ", ".join(f"{s} {sum((not found[n]) and r['subset'] == s for n, r in enumerate(rows))}" for s in SPLITS))

    # Exact duplicates.
    groups = defaultdict(list)
    for n, h in enumerate(hashes):
        groups[h].append(n)
    exact = {(i, j) for g in groups.values() if len(g) > 1 for i, j in combinations(sorted(g), 2)}

    # Near duplicates over all pairs, chunked.
    e = np.where(found[:, None], emb, 0)
    e = e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-12)
    near = {}
    for i0 in range(0, len(rows), 1000):
        sims = e[i0:i0 + 1000] @ e.T
        ii, jj = np.nonzero(sims >= NEAR)
        for a, b in zip(ii + i0, jj):
            if a < b and found[a] and found[b]:
                near[(int(a), int(b))] = float(sims[a - i0, b])
    for p in exact:
        near.setdefault(p, float(e[p[0]] @ e[p[1]]) if found[p[0]] and found[p[1]] else float("nan"))

    def report(pairs, title):
        print(f"\n{title}: {len(pairs)} pairs")
        by = Counter(split_pair(rows[i]["subset"], rows[j]["subset"]) for i, j in pairs)
        for key in ["train", "val", "test", "train-val", "train-test", "val-test"]:
            print(f"  {key:<11}{by[key]:>7}")
        for s in ("val", "test"):
            hit = {n for i, j in pairs for n, m in ((i, j), (j, i))
                   if rows[n]["subset"] == s and rows[m]["subset"] == "train"}
            races = Counter(RACES[int(rows[n]["race"])] for n in hit)
            print(f"  {s} images with a train partner: {len(hit)}  (" + ", ".join(f"{r} {races[r]}" for r in RACES) + ")")

    report(exact, "exact duplicates (same decoded pixels)")
    report(set(near), f"near duplicates (ArcFace cosine >= {NEAR}, exact pairs included)")
    for t in (0.5, 0.6, 0.7, 0.8, 0.9, 0.99):
        print(f"  pairs at cosine >= {t}: {sum(v >= t for v in near.values())}")

    ordered = sorted(near.items(), key=lambda kv: (-np.nan_to_num(kv[1], nan=2.0), kv[0]))
    if len(ordered) > MAX_REVIEW_PAIRS:
        print(f"\n{len(ordered)} pairs exceed {MAX_REVIEW_PAIRS}: review images not written (7-1 fallback rule).")
    else:
        write_review([(i, j, c, (i, j) in exact) for (i, j), c in ordered], rows, OUT, "duplicates_review.csv")
        print(f"\nwrote {len(ordered)} review pairs to {OUT / 'pairs'} and {OUT / 'duplicates_review.csv'}")

    # Impostor baseline review: within-cell val pairs at >= 0.5.
    cell = lambda n: (int(rows[n]["age"]) // 10 * 10, RACES[int(rows[n]["race"])])
    imp = [(i, j, c, (i, j) in exact) for (i, j), c in ordered
           if rows[i]["subset"] == "val" and rows[j]["subset"] == "val" and cell(i) == cell(j) and c >= IMPOSTOR_HIGH]
    got = Counter(cell(i) for i, _, _, _ in imp)
    with open(IMPOSTOR_CELLS) as f:
        want = {(int(r["decade"]), r["race"]): int(r["high_pairs"]) for r in csv.DictReader(f) if r["high_pairs"]}
    mismatch = {k: (got.get(k, 0), v) for k, v in want.items() if got.get(k, 0) != v}
    print(f"\nimpostor review: {len(imp)} within-cell val pairs at >= {IMPOSTOR_HIGH}; "
          f"per-cell counts match 4-7-5 summarized cells: {not mismatch} {mismatch if mismatch else ''}")
    print("  (4-7-5 counts cover only cells with >= 10 detected images; smaller cells are listed here too)")
    write_review(imp, rows, REVIEW_IMPOSTOR, "impostor_review.csv")
    print(f"wrote {len(imp)} pairs to {REVIEW_IMPOSTOR / 'pairs'} and {REVIEW_IMPOSTOR / 'impostor_review.csv'}")


if __name__ == "__main__":
    main()
