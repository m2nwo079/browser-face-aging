"""6-3-7 multi-point alignment development, on the TRAIN split only.

val samples (seeds 0-5) are never read here. Rules are fixed in docs/model-plan.md 6-3-7.

Modes:
  --template    build the MediaPipe landmark template from train official chips
                (seed 10, up to 100 per decade x race cell) -> eval/parity/align_template.json
  --select      measure S0-S3 on train seed 11 (up to 20 per cell, disjoint from seed 10)
                and apply the fixed selection rule
  --confirm S   measure candidate S on train seed 12 (up to 20 per cell, disjoint from
                seeds 10 and 11); pass = 6-3-1, 6-3-2 and 6-3-3 all pass

Usage:
  .venv/bin/python eval/align_dev.py --template
  .venv/bin/python eval/align_dev.py --select
  .venv/bin/python eval/align_dev.py --confirm S3
"""

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import align  # noqa: E402
import alignment_check as ac  # noqa: E402
import dlib_reproduce as dr  # noqa: E402
from age_eval import MivoloAge  # noqa: E402

TEMPLATE_FILE = align.ROOT / "eval/parity/align_template.json"

# MediaPipe FaceLandmarksConnections groups (mediapipe 1.2.3).
EYES = [7, 33, 133, 144, 145, 153, 154, 155, 157, 158, 159, 160, 161, 163, 173, 246,
        249, 263, 362, 373, 374, 380, 381, 382, 384, 385, 386, 387, 388, 390, 398, 466]
NOSE = [1, 2, 4, 5, 6, 19, 45, 48, 64, 94, 97, 98, 115, 168, 195, 197, 220, 275, 278, 294, 326, 327, 344, 440]
# Outer and inner upper lip paths, mouth corners included.
UPPER_LIP = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308]
# dlib point counts per region among its 33 fitted points: eyes 12, nose 9, upper lip 12.
S3_WEIGHTS = [12 / len(EYES)] * len(EYES) + [9 / len(NOSE)] * len(NOSE) + [12 / len(UPPER_LIP)] * len(UPPER_LIP)
CANDIDATES = {
    "S0": None,
    "S1": (EYES + NOSE + UPPER_LIP, None),
    "S2": (EYES + NOSE, None),
    "S3": (EYES + NOSE + UPPER_LIP, S3_WEIGHTS),
}


def train_rows():
    with open(dr.SPLIT_CSV) as f:
        return [r for r in csv.DictReader(f) if r["subset"] == "train"]


def cell(r):
    return int(r["age"]) // 10 * 10, dr.RACES[int(r["race"])]


def print_counts(picks):
    counts = Counter(cell(r) for r in picks)
    print("  per cell: " + ", ".join(f"{d}s {x}: {n}" for (d, x), n in sorted(counts.items())))


def build_template():
    picks = dr.sample(train_rows(), 100, 10)
    print(f"template: train seed 10, up to 100 per cell: {len(picks)} drawn")
    print_counts(picks)
    lm = align.make_landmarker()
    pts, used, missing = [], [], Counter()
    for r in picks:
        p = align.detect(lm, dr.load_rgb(dr.CHIP_DIR / r["file"]))
        if p is None:
            missing[cell(r)] += 1
            continue
        pts.append(p)
        used.append(r)
    pts = np.stack(pts)
    print(f"  no MediaPipe face: {sum(missing.values())}  " + ", ".join(f"{d}s {x}: {n}" for (d, x), n in sorted(missing.items())))
    print(f"  used {len(used)}")
    sd = pts.std(axis=0)
    for name, idx in (("eyes", EYES), ("nose", NOSE), ("upper lip", UPPER_LIP)):
        print(f"  spread of {name} points across chips (mean SD x, y px): {sd[idx, 0].mean():.2f}, {sd[idx, 1].mean():.2f}")
    out = {
        "source": "mean MediaPipe landmark positions on train official UTKFace chips (eval/align_dev.py --template)",
        "split": "train", "seed": 10, "per_cell": 100, "drawn": len(picks), "used": len(used),
        "mediapipe": align.CONFIG["python_mediapipe"], "model_sha256": align.CONFIG["model_sha256"],
        "points": [[round(float(x), 4), round(float(y), 4)] for x, y in pts.mean(axis=0)],
    }
    TEMPLATE_FILE.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {TEMPLATE_FILE}  sha256 {hashlib.sha256(TEMPLATE_FILE.read_bytes()).hexdigest()}")


def crop(name, points, src_rgb, template):
    if CANDIDATES[name] is None:
        return align.warp(src_rgb, *align.similarity_from_eyes(*align.eye_centers(points)))
    idx, w = CANDIDATES[name]
    return align.warp(src_rgb, *align.similarity_from_points(points, template, idx, w))


def measure(picks, names):
    """6-3 measurement on train picks for each candidate. Returns {name: rows}."""
    template = np.array(json.loads(TEMPLATE_FILE.read_text())["points"])
    lm = align.make_landmarker()
    rep = dr.Reproducer()
    age_model = MivoloAge(device="mps" if torch.backends.mps.is_available() else "cpu")
    rows = {n: [] for n in names}
    excluded = defaultdict(Counter)
    for r in picks:
        key = cell(r)
        src = dr.wild_path(r["file"])
        if src is None:
            excluded["no original"][key] += 1
            continue
        src_rgb = np.asarray(Image.open(src).convert("RGB"))
        official = dr.load_rgb(dr.CHIP_DIR / r["file"])
        ref = dr.gray(official)
        status, dlib_res, dlib_chip = ac.dlib_match(rep, src_rgb, ref)
        if status == "multi-face not separated":
            excluded[status][key] += 1
            continue
        points = align.detect(lm, src_rgb)
        if points is None:
            excluded["no face (our pipeline)"][key] += 1
            continue
        s_ref = dr.ssim128(dlib_chip, official) if dlib_chip is not None else None
        crops = {n: crop(n, points, src_rgb, template) for n in names}
        ages = age_model.predict(torch.stack([ac.to_model_input(c) for c in (*crops.values(), official)])).tolist()
        for i, n in enumerate(names):
            w, _ = dr.register(ref, dr.gray(crops[n]))
            if w is None:
                excluded[f"registration failed ({n})"][key] += 1
                continue
            dx, dy, rot, sc = dr.decompose(w)
            rows[n].append({
                "file": r["file"], "key": key, "t": math.hypot(dx, dy), "rot": rot, "sc": sc,
                "ssim": dr.ssim128(crops[n], official), "s_ref": s_ref,
                "age_ours": ages[i], "age_official": ages[-1],
            })
    for reason, cells in excluded.items():
        print(f"  excluded ({reason}): {sum(cells.values())}  " + ", ".join(f"{d}s {x}: {n}" for (d, x), n in sorted(cells.items())))
    print(f"  pairs without dlib S_ref (kept for geometry and age, left out of SSIM): "
          + ", ".join(f"{n} {sum(x['s_ref'] is None for x in rows[n])}" for n in names))
    return rows


def geometry(rows):
    """6-3-1 medians and pass flag over (translation, |rotation|, |scale|)."""
    vals = [np.array([r["t"] for r in rows]), np.abs([r["rot"] for r in rows]), np.abs([r["sc"] for r in rows])]
    limits = [ac.GEO["translation_px"], ac.GEO["rotation_deg"], ac.GEO["scale_pct"]]
    meds = [np.median(v) for v in vals]
    ok = all(np.median(v) <= m and np.percentile(v, 95) <= p for v, (m, p) in zip(vals, limits))
    return meds, ok, sum(md / m for md, (m, _) in zip(meds, limits))


def save(rows, path):
    with open(path, "w") as f:
        f.write("candidate,file,decade,race,translation_px,rotation_deg,scale_pct,ssim,s_ref,age_ours,age_official\n")
        for n, rs in rows.items():
            for r in rs:
                s_ref = "" if r["s_ref"] is None else f"{r['s_ref']:.4f}"
                f.write(f"{n},{r['file']},{r['key'][0]},{r['key'][1]},{r['t']:.4f},{r['rot']:.4f},{r['sc']:.4f},"
                        f"{r['ssim']:.4f},{s_ref},{r['age_ours']:.3f},{r['age_official']:.3f}\n")
    print(f"wrote {path}")


def select():
    train = train_rows()
    seed10 = {r["file"] for r in dr.sample(train, 100, 10)}
    picks = dr.sample(train, 20, 11, exclude=seed10)
    print(f"select: train seed 11, up to 20 per cell, disjoint from seed 10: {len(picks)} drawn")
    print_counts(picks)
    names = list(CANDIDATES)
    rows = measure(picks, names)
    scores = {}
    for n in names:
        ac.judge(rows[n], f"{n}, train seed 11")
        meds, ok, score = geometry(rows[n])
        print(f"  6-3-1 all three: {'PASS' if ok else 'FAIL'}, score (sum of median / limit) {score:.3f}")
        if ok:
            scores[n] = score
    save(rows, dr.OUT_DIR / "align_dev_select_seed11.csv")
    if not scores:
        print("\nSELECTION: no candidate passed all three 6-3-1 items. Nothing selected; report to the planning owner.")
        return 1
    best = min(scores, key=scores.get)
    print(f"\nSELECTION: {best} (passing candidates and scores: " + ", ".join(f"{n} {s:.3f}" for n, s in scores.items()) + ")")
    return 0


def confirm(name):
    train = train_rows()
    seed10 = {r["file"] for r in dr.sample(train, 100, 10)}
    seed11 = {r["file"] for r in dr.sample(train, 20, 11, exclude=seed10)}
    picks = dr.sample(train, 20, 12, exclude=seed10 | seed11)
    print(f"confirm {name}: train seed 12, up to 20 per cell, disjoint from seeds 10 and 11: {len(picks)} drawn")
    print_counts(picks)
    rows = measure(picks, [name])
    geo_ok, ssim_ok, age_ok = ac.judge(rows[name], f"{name}, train seed 12")
    print("\nby race (reported only):")
    by_race = defaultdict(list)
    for r in rows[name]:
        by_race[r["key"][1]].append(r)
    for race in dr.RACES:
        rs = by_race[race]
        if rs:
            d = np.array([r["age_ours"] - r["age_official"] for r in rs])
            print(f"  {race:<7} n {len(rs):>3}  translation median {np.median([r['t'] for r in rs]):.3f}  "
                  f"|rotation| median {np.median(np.abs([r['rot'] for r in rs])):.3f}  "
                  f"|scale| median {np.median(np.abs([r['sc'] for r in rs])):.3f}  "
                  f"age mean |diff| {np.abs(d).mean():.3f}  signed {d.mean():+.3f}")
    save(rows, dr.OUT_DIR / f"align_dev_confirm_seed12_{name}.csv")
    ok = geo_ok and ssim_ok and age_ok
    print(f"\nCONFIRMATION ({name}, train seed 12): {'PASS' if ok else 'FAIL'} "
          f"(geometry {'PASS' if geo_ok else 'FAIL'}, SSIM {'PASS' if ssim_ok else 'FAIL'}, age {'PASS' if age_ok else 'FAIL'})")
    return 0 if ok else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--template", action="store_true")
    mode.add_argument("--select", action="store_true")
    mode.add_argument("--confirm", choices=list(CANDIDATES))
    args = parser.parse_args()
    if args.template:
        build_template()
    elif args.select:
        sys.exit(select())
    else:
        sys.exit(confirm(args.confirm))
