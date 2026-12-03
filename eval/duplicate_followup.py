"""Follow-ups to the duplicate check (docs/model-plan.md 7-4), reusing the embeddings that
eval/duplicate_check.py cached in eval/results/duplicates/embeddings_det128.npz.

Modes:
  --bands     stratified review sample of cross-split pairs by ArcFace cosine band
              (BANDS, SAMPLE_PER_BAND per band, seed SEED; all pairs if a band is smaller).
              Side-by-side PNGs and a CSV with an empty label column, under
              eval/results/duplicates/band_review/ (not committed).
  --counts    how many exact duplicates each completed measurement included.
              Near duplicates are not counted until the band rule is set (7-4).
  --band-rest the 0.8-0.9 cross-split pairs not in the band sample, for full labeling (7-7),
              written to eval/results/duplicates/band_08_09_rest/ (not committed).
  --pixel     image-level same-photo measure (7-8) on the labeled 0.7-0.9 pairs: score
              distributions per label and their overlap. No threshold is chosen here.
  --remaining-07-08  count the 0.7-0.8 train-val and train-test pairs still needing review
              after removing pairs whose val or test image is already excluded (7-9).
  --subset-counts  per decade x race image counts of the main evaluation set and the strict
              diagnostic subset for val and test (7-10). No list is written.
  --impostor  recompute the impostor baseline (4-7-5) from the cached embeddings, excluding
              the review pairs labeled same photo or same person (7-6). Unsure pairs are
              kept and counted separately. First checks that the cached embeddings reproduce
              eval/results/impostor_baseline/cells.csv exactly.

Usage:
  .venv/bin/python eval/duplicate_followup.py --bands
  .venv/bin/python eval/duplicate_followup.py --counts
  .venv/bin/python eval/duplicate_followup.py --impostor
  .venv/bin/python eval/duplicate_followup.py --band-rest
  .venv/bin/python eval/duplicate_followup.py --pixel
"""

import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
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


def band_rest():
    rows = load_rows()
    exact = exact_pairs(rows)
    with open(dc.OUT / "band_review" / "band_review.csv") as f:
        done = {frozenset((r["file_a"], r["file_b"])) for r in csv.DictReader(f)}
    rest = [(i, j, c, (i, j) in exact) for i, j, c in sorted(cross_split_pairs(rows))
            if 0.8 <= c < 0.9 and frozenset((rows[i]["file"], rows[j]["file"])) not in done]
    out = dc.OUT / "band_08_09_rest"
    dc.write_review(rest, rows, out, "band_08_09_rest.csv")
    print(f"0.8-0.9 cross-split pairs not in the band sample: {len(rest)} -> {out / 'band_08_09_rest.csv'}")


def gray(path):
    from PIL import Image

    return np.asarray(Image.open(path).convert("L"), dtype=np.float64)


def ncc_score(file_a, file_b):
    """Max over (as is, mirrored) of the normalized cross-correlation of the central 75 percent
    of 64 px grayscale chips after a light blur (7-8)."""
    import cv2

    def prep(g):
        g = cv2.resize(g, (64, 64), interpolation=cv2.INTER_AREA)
        g = cv2.GaussianBlur(g, (5, 5), 1.0)
        return g[8:56, 8:56]

    a, b = prep(gray(dc.DATA_DIR / file_a)), prep(gray(dc.DATA_DIR / file_b))

    def ncc(x, y):
        x, y = x - x.mean(), y - y.mean()
        return float((x * y).sum() / np.sqrt((x * x).sum() * (y * y).sum()))

    return max(ncc(a, b), ncc(a, b[:, ::-1]))


def ssim_score(file_a, file_b):
    a, b = dr.load_rgb(dc.DATA_DIR / file_a), dr.load_rgb(dc.DATA_DIR / file_b)
    return max(dr.ssim128(a, b), dr.ssim128(a, np.ascontiguousarray(b[:, ::-1])))


def auc(pos, neg):
    """P(score of a same-photo pair > score of a same-person pair), ties count half."""
    pos, neg = np.asarray(pos), np.asarray(neg)
    return float(((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (len(pos) * len(neg)))


def pixel():
    pairs = []
    for path in (dc.OUT / "band_review" / "band_review.csv", dc.OUT / "band_08_09_rest" / "band_08_09_rest.csv"):
        with open(path) as f:
            rows = list(csv.DictReader(f))
        col = [k for k in rows[0] if k.startswith("label")][0]
        pairs += [(r["file_a"], r["file_b"], float(r["cosine"]), r[col]) for r in rows if 0.7 <= float(r["cosine"]) < 0.9]
    labels = ["same photo", "same person", "different person", "unsure"]
    scored = [(fa, fb, c, lab, ncc_score(fa, fb), ssim_score(fa, fb)) for fa, fb, c, lab in pairs]
    print(f"labeled pairs at cosine 0.7-0.9: {len(scored)}  " + ", ".join(f"{l} {sum(x[3] == l for x in scored)}" for l in labels))
    for k, name in ((4, "NCC (proposed): 64 px gray, light blur, central 48x48, max with mirror"),
                    (5, "SSIM 128 px gray (comparison), max with mirror")):
        print(f"\n{name}")
        print(f"  {'label':<18}{'n':>4}{'min':>8}{'p5':>8}{'median':>8}{'p95':>8}{'max':>8}")
        by = {l: np.array([x[k] for x in scored if x[3] == l]) for l in labels}
        for l in labels:
            v = by[l]
            if len(v):
                print(f"  {l:<18}{len(v):>4}{v.min():>8.3f}{np.percentile(v, 5):>8.3f}{np.median(v):>8.3f}"
                      f"{np.percentile(v, 95):>8.3f}{v.max():>8.3f}")
        photo, person = by["same photo"], by["same person"]
        print(f"  AUC same photo vs same person: {auc(photo, person):.3f}")
        print(f"  same-photo pairs at or below the highest same-person score ({person.max():.3f}): {(photo <= person.max()).sum()} of {len(photo)}")
        print(f"  same-person pairs at or above the lowest same-photo score ({photo.min():.3f}): {(person >= photo.min()).sum()} of {len(person)}")
        edges = np.round(np.arange(0.0, 1.0001, 0.05), 2)
        print("  histogram (lower bin edge: same photo / same person / different person)")
        for lo in edges[:-1]:
            hi = lo + 0.05
            cnt = [int(((by[l] >= lo) & ((by[l] < hi) if hi < 1.0 else (by[l] <= 1.0))).sum()) for l in labels[:3]]
            if any(cnt):
                print(f"    {lo:.2f}  {cnt[0]:>3} / {cnt[1]:>3} / {cnt[2]:>3}")
        below = sum(int((by[l] < 0).sum()) for l in labels[:3])
        if below:
            print(f"    below 0: {below}")
    with open(dc.OUT / "pixel_check.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file_a", "file_b", "cosine", "label", "ncc", "ssim128"])
        for fa, fb, c, lab, n, ss in scored:
            w.writerow([fa, fb, f"{c:.4f}", lab, f"{n:.4f}", f"{ss:.4f}"])
    print(f"\nwrote {dc.OUT / 'pixel_check.csv'}")


def label_col(rows):
    return [k for k in rows[0] if k.startswith("label")][0]


def remaining_07_08():
    rows = load_rows()
    exact = exact_pairs(rows)
    pairs = cross_split_pairs(rows)
    file_idx = {r["file"]: n for n, r in enumerate(rows)}
    labeled = {}
    for path in (dc.OUT / "band_review" / "band_review.csv", dc.OUT / "band_08_09_rest" / "band_08_09_rest.csv"):
        with open(path) as f:
            rs = list(csv.DictReader(f))
        col = label_col(rs)
        for r in rs:
            labeled[frozenset((file_idx[r["file_a"]], file_idx[r["file_b"]]))] = r[col]

    def train_side(i, j):
        """The val or test image of a train-val or train-test pair, else None."""
        si, sj = rows[i]["subset"], rows[j]["subset"]
        if si == "train" and sj != "train":
            return j
        if sj == "train" and si != "train":
            return i
        return None

    excluded = {}
    for i, j in exact:
        k = train_side(i, j)
        if k is not None:
            excluded.setdefault(k, "pixel-identical")
    for i, j, c in pairs:
        k = train_side(i, j)
        if k is None:
            continue
        if c >= 0.9:
            excluded.setdefault(k, "cosine >= 0.9")
        elif c >= 0.8 and labeled.get(frozenset((i, j))) == "same photo":
            excluded.setdefault(k, "0.8-0.9 labeled same photo")
    print("val/test images on the exclusion list so far (train partner judged same photo):")
    for s in ("val", "test"):
        reasons = Counter(v for k, v in excluded.items() if rows[k]["subset"] == s)
        print(f"  {s}: {sum(reasons.values())}  " + ", ".join(f"{r} {n}" for r, n in reasons.items()))

    band = [(i, j, c) for i, j, c in pairs if 0.7 <= c < 0.8]
    kept = [(i, j, c) for i, j, c in band if train_side(i, j) is not None]
    rest = [(i, j, c) for i, j, c in kept if train_side(i, j) not in excluded]
    already = [p for p in rest if frozenset(p[:2]) in labeled]
    print(f"\n0.7-0.8 cross-split pairs: {len(band)}; train-val or train-test: {len(kept)}; "
          f"after dropping pairs whose val/test image is already excluded: {len(rest)}")
    by = Counter("train-" + rows[train_side(i, j)]["subset"] for i, j, _ in rest)
    print("  remaining per split pair: " + ", ".join(f"{k} {by[k]}" for k in ("train-val", "train-test")))
    print(f"  of these, already labeled in the band sample: {len(already)}  "
          + ", ".join(f"{l} {n}" for l, n in Counter(labeled[frozenset(p[:2])] for p in already).items()))
    print(f"  still unlabeled: {len(rest) - len(already)}")
    print(f"  distinct val/test images in the remaining pairs: {len({train_side(i, j) for i, j, _ in rest})}")


def subset_counts():
    rows = load_rows()
    exact = exact_pairs(rows)
    pairs = cross_split_pairs(rows)
    file_idx = {r["file"]: n for n, r in enumerate(rows)}
    labeled = {}
    for path in (dc.OUT / "band_review" / "band_review.csv", dc.OUT / "band_08_09_rest" / "band_08_09_rest.csv"):
        with open(path) as f:
            rs = list(csv.DictReader(f))
        col = label_col(rs)
        for r in rs:
            labeled[frozenset((file_idx[r["file_a"]], file_idx[r["file_b"]]))] = r[col]

    def eval_side(i, j):
        si, sj = rows[i]["subset"], rows[j]["subset"]
        if si == "train" and sj != "train":
            return j
        if sj == "train" and si != "train":
            return i
        return None

    main_ex, strict_ex = set(), set()
    for i, j in exact:
        k = eval_side(i, j)
        if k is not None:
            main_ex.add(k)
    for i, j, c in pairs:
        k = eval_side(i, j)
        if k is None:
            continue
        lab = labeled.get(frozenset((i, j)))
        if c >= 0.9 or lab == "same photo":
            main_ex.add(k)
        if lab == "same person" or (0.7 <= c < 0.8 and lab is None):
            strict_ex.add(k)
    strict_ex |= main_ex
    cell = lambda n: (int(rows[n]["age"]) // 10 * 10, dc.RACES[int(rows[n]["race"])])
    print("main = split minus confirmed duplicates of train (pixel-identical, cosine >= 0.9, same-photo labels)")
    print("strict = main minus images with an unlabeled 0.7-0.8 train match or a same-person-labeled train match")
    print(f"{'decade':<7}{'race':<8}" + "".join(f"{s + ' ' + h:>12}" for s in ("val", "test") for h in ("split", "main", "strict", "lost")))
    tot = Counter()
    for decade in range(20, 90, 10):
        for race in dc.RACES:
            line = f"{decade}s{'':<4}{race:<8}"
            for s in ("val", "test"):
                idx = [n for n, r in enumerate(rows) if r["subset"] == s and cell(n) == (decade, race)]
                n_main = sum(n not in main_ex for n in idx)
                n_strict = sum(n not in strict_ex for n in idx)
                line += f"{len(idx):>12}{n_main:>12}{n_strict:>12}{n_main - n_strict:>12}"
                tot[(s, "split")] += len(idx)
                tot[(s, "main")] += n_main
                tot[(s, "strict")] += n_strict
            print(line)
    print(f"{'all':<15}" + "".join(f"{tot[(s, 'split')]:>12}{tot[(s, 'main')]:>12}{tot[(s, 'strict')]:>12}"
                                  f"{tot[(s, 'main')] - tot[(s, 'strict')]:>12}" for s in ("val", "test")))
    print("\nper race (val + test)")
    for race in dc.RACES:
        idx = [n for n, r in enumerate(rows) if r["subset"] in ("val", "test") and cell(n)[1] == race]
        n_main = sum(n not in main_ex for n in idx)
        n_strict = sum(n not in strict_ex for n in idx)
        note = "  (main audience)" if race == "Asian" else ""
        print(f"  {race:<8} split {len(idx):>5}  main {n_main:>5}  strict {n_strict:>5}  lost {n_main - n_strict:>4}{note}")
    extra = strict_ex - main_ex
    print(f"\nimages removed only in strict: {len(extra)} (val {sum(rows[n]['subset'] == 'val' for n in extra)}, "
          f"test {sum(rows[n]['subset'] == 'test' for n in extra)})")


def impostor():
    rows = load_rows()
    data = np.load(dc.OUT / "embeddings_det128.npz")
    assert list(data["files"]) == [r["file"] for r in rows]
    emb = {r["file"]: e for r, e in zip(rows, data["emb"])}
    with open(dc.REVIEW_IMPOSTOR / "impostor_review.csv") as f:
        review = list(csv.DictReader(f))
    label_col = [k for k in review[0] if k.startswith("label")][0]
    assert all(r[label_col] for r in review), "unlabeled impostor review pairs"
    drop = {frozenset((r["file_a"], r["file_b"])) for r in review if r[label_col] in ("same photo", "same person")}
    unsure = {frozenset((r["file_a"], r["file_b"])) for r in review if r[label_col] == "unsure"}
    with open(dc.ROOT / "eval/results/impostor_baseline/cells.csv") as f:
        old = {(int(r["decade"]), r["race"]): r for r in csv.DictReader(f)}

    cells = defaultdict(list)
    for r in rows:
        if r["subset"] == "val" and not np.isnan(emb[r["file"]]).any():
            cells[(int(r["age"]) // 10 * 10, dc.RACES[int(r["race"])])].append(r["file"])

    def sims_for(files, skip):
        e = np.stack([emb[f] for f in files])
        e = e / np.linalg.norm(e, axis=1, keepdims=True)
        out = []
        for i, j in combinations(range(len(files)), 2):
            if frozenset((files[i], files[j])) not in skip:
                out.append(float(e[i] @ e[j]))
        return np.array(out)

    def fmt(s):
        return (f"{len(s):>7}{np.median(s):>8.3f}{np.percentile(s, 95):>8.3f}{np.percentile(s, 99):>8.3f}"
                f"{s.max():>8.3f}{int((s >= 0.5).sum()):>6}")

    reproduced = True
    print("impostor baseline: old (4-7-5) vs new (review pairs labeled same photo or same person removed)")
    print(f"removed pairs {len(drop)}, unsure pairs kept {len(unsure)}; cells need >= 10 detected images")
    print(f"{'decade':<7}{'race':<8}{'':>4}{'pairs':>7}{'median':>8}{'p95':>8}{'p99':>8}{'max':>8}{'high':>6}{'removed':>9}{'unsure':>8}")
    pooled_old, pooled_new = defaultdict(list), defaultdict(list)
    for key in sorted(cells):
        files = sorted(cells[key])
        if len(files) < 2:
            continue
        s_old, s_new = sims_for(files, set()), sims_for(files, drop)
        pooled_old[key[1]].append(s_old)
        pooled_new[key[1]].append(s_new)
        if len(files) < 10:
            continue
        o = old[key]
        same = (len(s_old) == int(o["pairs"]) and f"{np.median(s_old):.4f}" == o["median"]
                and f"{np.percentile(s_old, 99):.4f}" == o["p99"] and f"{s_old.max():.4f}" == o["max"])
        reproduced &= same
        removed = len(s_old) - len(s_new)
        n_unsure = sum(1 for p in unsure if set(p) <= set(files))
        print(f"{key[0]}s{'':<4}{key[1]:<8}{'old':>4}{fmt(s_old)}")
        print(f"{'':<15}{'new':>4}{fmt(s_new)}{removed:>9}{n_unsure:>8}")
    print("\nper race, pooled over within-cell pairs")
    for race in dc.RACES:
        if pooled_old[race]:
            note = "  (main audience)" if race == "Asian" else ""
            print(f"{race:<15}{'old':>4}{fmt(np.concatenate(pooled_old[race]))}{note}")
            print(f"{'':<15}{'new':>4}{fmt(np.concatenate(pooled_new[race]))}")
    print(f"\ncached embeddings reproduce 4-7-5 cells.csv (pairs, median, p99, max): {reproduced}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--bands", action="store_true")
    g.add_argument("--counts", action="store_true")
    g.add_argument("--impostor", action="store_true")
    g.add_argument("--band-rest", action="store_true")
    g.add_argument("--pixel", action="store_true")
    g.add_argument("--remaining-07-08", action="store_true")
    g.add_argument("--subset-counts", action="store_true")
    a = p.parse_args()
    if a.bands:
        bands()
    elif a.counts:
        counts()
    elif a.band_rest:
        band_rest()
    elif a.pixel:
        pixel()
    elif a.remaining_07_08:
        remaining_07_08()
    elif a.subset_counts:
        subset_counts()
    else:
        impostor()
