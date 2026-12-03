"""Build the evaluation exclusion lists and the train deduplication list (docs/model-plan.md 7-10, 7-11).

Inputs (deterministic):
  - ml/outputs/split/utkface_split.csv (the frozen split)
  - pixel hashes of the aligned chips (recomputed here)
  - ArcFace embeddings cached by eval/duplicate_check.py (eval/results/duplicates/embeddings_det128.npz);
    run that script first if the cache is missing
  - the planning owner's labels in eval/labels/ (tracked)

Outputs (tracked, eval/lists/):
  main_exclusions.csv    val/test images excluded from the main evaluation set: a train partner is
                         pixel-identical, at cosine >= 0.9, or labeled same photo (any band)
  strict_exclusions.csv  everything excluded from the strict diagnostic subset: the main exclusions
                         plus images with an unlabeled 0.7-0.8 train match or a train partner labeled
                         same person (any band)
  train_dedup_drop.csv   train images dropped by the training data loader: per group of train images
                         joined by pixel identity or cosine >= 0.9, the first file name in sorted order
                         is kept

Each row lists every reason that applies and the train partner with the highest cosine.

Usage: .venv/bin/python eval/build_lists.py
"""

import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))
import duplicate_check as dc  # noqa: E402
import duplicate_followup as df  # noqa: E402

LABELS = ROOT / "eval/labels"
LISTS = ROOT / "eval/lists"
SAME_PHOTO_COS = 0.9
BAND_LO, BAND_HI = 0.7, 0.8


def load_labels(rows):
    idx = {r["file"]: n for n, r in enumerate(rows)}
    labels = {}
    for name in ("band_review_labels.csv", "band_08_09_rest_labels.csv"):
        with open(LABELS / name) as f:
            for r in csv.DictReader(f):
                labels[frozenset((idx[r["file_a"]], idx[r["file_b"]]))] = r["label"]
    return labels


def normalized_embeddings(rows):
    data = np.load(dc.OUT / "embeddings_det128.npz")
    assert list(data["files"]) == [r["file"] for r in rows], "embedding cache does not match the split CSV"
    emb = data["emb"]
    found = ~np.isnan(emb).any(axis=1)
    e = np.where(found[:, None], emb, 0)
    return e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-12), found


def main():
    rows = df.load_rows()
    labels = load_labels(rows)
    exact = df.exact_pairs(rows)
    e, found = normalized_embeddings(rows)
    train = np.array([r["subset"] == "train" for r in rows])

    # val/test image -> {reason}, and its best train partner (highest cosine).
    main_r, strict_r = defaultdict(set), defaultdict(set)
    partner = {}

    def note(k, t, cos, reasons_map, reason):
        reasons_map[k].add(reason)
        if k not in partner or cos > partner[k][1]:
            partner[k] = (t, cos)

    for i, j in exact:
        if train[i] != train[j]:
            k, t = (j, i) if train[i] else (i, j)
            note(k, t, float(e[i] @ e[j]) if found[i] and found[j] else 1.0, main_r, "pixel-identical")
    for i, j, c in df.cross_split_pairs(rows):
        if train[i] == train[j]:
            continue
        k, t = (j, i) if train[i] else (i, j)
        lab = labels.get(frozenset((i, j)))
        if c >= SAME_PHOTO_COS:
            note(k, t, c, main_r, f"cosine>={SAME_PHOTO_COS}")
        if lab == "same photo":
            note(k, t, c, main_r, "labeled same photo")
        if lab == "same person":
            note(k, t, c, strict_r, "labeled same person")
        if lab is None and BAND_LO <= c < BAND_HI:
            note(k, t, c, strict_r, f"unlabeled {BAND_LO}-{BAND_HI} match")

    LISTS.mkdir(parents=True, exist_ok=True)
    order = lambda ks: sorted(ks, key=lambda n: (rows[n]["subset"], rows[n]["file"]))
    with open(LISTS / "main_exclusions.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "file", "reasons", "train_partner", "partner_cosine"])
        for k in order(main_r):
            w.writerow([rows[k]["subset"], rows[k]["file"], ";".join(sorted(main_r[k])),
                        rows[partner[k][0]]["file"], f"{partner[k][1]:.4f}"])
    strict_all = set(main_r) | set(strict_r)
    with open(LISTS / "strict_exclusions.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "file", "in_main_exclusions", "reasons", "train_partner", "partner_cosine"])
        for k in order(strict_all):
            reasons = sorted(main_r.get(k, set()) | strict_r.get(k, set()))
            w.writerow([rows[k]["subset"], rows[k]["file"], int(k in main_r), ";".join(reasons),
                        rows[partner[k][0]]["file"], f"{partner[k][1]:.4f}"])

    # Train deduplication: union-find over train pairs joined by pixel identity or cosine >= 0.9.
    parent = {}

    def find(x):
        while parent.get(x, x) != x:
            x = parent[x]
        return x

    def union(a, b, reason, edges):
        edges[(min(a, b), max(a, b))] = reason
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    edges = {}
    tidx = np.nonzero(train)[0]
    for i, j in exact:
        if train[i] and train[j]:
            union(i, j, "pixel-identical", edges)
    et = e[tidx]
    for a0 in range(0, len(tidx), 1000):
        sims = et[a0:a0 + 1000] @ et.T
        for a, b in zip(*np.nonzero(sims >= SAME_PHOTO_COS)):
            i, j = int(tidx[a0 + a]), int(tidx[b])
            if i < j and found[i] and found[j]:
                union(i, j, edges.get((i, j), f"cosine>={SAME_PHOTO_COS}"), edges)
    groups = defaultdict(list)
    for n in {x for pair in edges for x in pair}:
        groups[find(n)].append(n)
    dropped = []
    for members in groups.values():
        names = sorted(rows[n]["file"] for n in members)
        reasons = sorted({r for (i, j), r in edges.items() if i in members})
        dropped += [(name, names[0], len(names), ";".join(reasons)) for name in names[1:]]
    dropped.sort()
    with open(LISTS / "train_dedup_drop.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "kept_file", "group_size", "group_reasons"])
        w.writerows(dropped)

    for s in ("val", "test"):
        n_split = sum(r["subset"] == s for r in rows)
        n_main = sum(rows[k]["subset"] == s for k in main_r)
        n_strict = sum(rows[k]["subset"] == s for k in strict_all)
        print(f"{s}: split {n_split}, main set {n_split - n_main} ({n_main} excluded), "
              f"strict subset {n_split - n_strict} ({n_strict} excluded)")
    print(f"train: {int(train.sum())} images, {len(groups)} duplicate groups, {len(dropped)} dropped by the loader, "
          f"{int(train.sum()) - len(dropped)} kept")
    print(f"wrote {LISTS / 'main_exclusions.csv'}, {LISTS / 'strict_exclusions.csv'}, {LISTS / 'train_dedup_drop.csv'}")


if __name__ == "__main__":
    main()
