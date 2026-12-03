"""6-3 alignment consistency check: our pipeline (eval/align.py, S3 multi-point fit,
MediaPipe CPU) vs the official UTKFace chips.

Sample (docs/model-plan.md 6-3-4, 6-3-7): val, seed 1, up to 20 per decade x race cell,
seed 0 sample files excluded (seed 0 was used to find the cause and change the pipeline).
The first run (6-3-5) used seed 0 with the two-eye pipeline; its CSV is kept unchanged.

Criteria are fixed in docs/model-plan.md 6-3-1 (geometry, primary), 6-3-2 (SSIM guard,
delta_geo 0.1388) and 6-3-3 (MiVOLO predicted-age difference). The only correspondence
exclusion is the dlib multi-face separation rule (6-3-0-3). A diagnostic subset (pairs
whose dlib reproduction is within all three 6-3-0 limits) is reported, not judged.

Reporting only, not criteria (6-5-5): per-cell judgement sample counts, residual median and
p95 per decade x race, and the MiVOLO age difference per race and per cell.

Python MediaPipe here stands for the browser CPU path (S3 passed 6-5 in Chrome and Safari
on macOS, 6-5-6).

Usage:
  .venv/bin/python eval/alignment_check.py                  (default: val seed 1 judgement)
  .venv/bin/python eval/alignment_check.py --train-seed12    (script validation only: the 6-3-8
      train seed 12 sample, must reproduce the recorded 6-3-8 numbers; reads no val data)
"""

import argparse
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import functional as TF

sys.path.insert(0, str(Path(__file__).resolve().parent))
import align  # noqa: E402
import dlib_reproduce as dr  # noqa: E402
from age_eval import MivoloAge  # noqa: E402

# 6-3-1 limits (median, p95).
GEO = {"translation_px": (2.0, 5.0), "rotation_deg": (1.0, 3.0), "scale_pct": (2.0, 5.0)}
# 6-3-2.
DELTA_GEO = 0.1388
# 6-3-3.
AGE_ABS, AGE_SIGNED = 1.0, 0.5
COMBO = (68, 200, 0.2)


def to_model_input(rgb):
    """Same 128 px [-1, 1] path as ml/data.py."""
    img = TF.resize(Image.fromarray(rgb), [128, 128], antialias=True)
    return TF.to_tensor(img) * 2 - 1


def dlib_match(rep, src_rgb, ref):
    """dlib reproduction with the 6-3-0 correspondence logic. Returns (status, residual, chip)."""
    cands = []
    for chip in rep.chips(src_rgb, *COMBO):
        w, _ = dr.register(ref, dr.gray(chip))
        if w is not None:
            t = dr.decompose(w)
            cands.append((dr.residual_d(*t), t, chip))
    if not cands:
        return "no dlib face", None, None
    cands.sort(key=lambda c: c[0])
    if len(cands) > 1 and not (cands[1][0] >= dr.SEP_ABS and cands[1][0] >= dr.SEP_RATIO * cands[0][0]):
        return "multi-face not separated", None, None
    return "ok", cands[0][1], cands[0][2]


def judge(rows, label):
    t = np.array([r["t"] for r in rows])
    rot = np.abs([r["rot"] for r in rows])
    sc = np.abs([r["sc"] for r in rows])
    print(f"\n[{label}] n {len(rows)}")
    geo_ok = True
    for name, vals in (("translation_px", t), ("rotation_deg", rot), ("scale_pct", sc)):
        med, p95 = np.median(vals), np.percentile(vals, 95)
        lim_m, lim_p = GEO[name]
        ok = med <= lim_m and p95 <= lim_p
        geo_ok &= ok
        print(f"  6-3-1 {name:<15} median {med:.3f} (<= {lim_m})  p95 {p95:.3f} (<= {lim_p})  {'PASS' if ok else 'FAIL'}")

    with_ref = [r for r in rows if r["s_ref"] is not None]
    above = sum(r["ssim"] >= r["s_ref"] - DELTA_GEO for r in with_ref)
    med_ours = np.median([r["ssim"] for r in with_ref])
    med_ref = np.median([r["s_ref"] for r in with_ref])
    ssim_ok = above >= 0.5 * len(with_ref) and med_ours >= med_ref - DELTA_GEO
    print(f"  6-3-2 SSIM: {above} of {len(with_ref)} images >= S_ref - {DELTA_GEO} (need >= 50%), "
          f"median SSIM(ours) {med_ours:.4f} >= median S_ref {med_ref:.4f} - {DELTA_GEO}  {'PASS' if ssim_ok else 'FAIL'}")

    diff = np.array([r["age_ours"] - r["age_official"] for r in rows])
    age_ok = np.abs(diff).mean() <= AGE_ABS and abs(diff.mean()) <= AGE_SIGNED
    print(f"  6-3-3 MiVOLO age (ours - official): mean |diff| {np.abs(diff).mean():.3f} (<= {AGE_ABS}), "
          f"mean signed {diff.mean():+.3f} (|.| <= {AGE_SIGNED})  {'PASS' if age_ok else 'FAIL'}")
    return geo_ok, ssim_ok, age_ok


def measure(picks):
    """6-3 measurement of the current pipeline on picks. Returns (rows, excluded)."""
    lm = align.make_landmarker()
    rep = dr.Reproducer()
    age_model = MivoloAge(device="mps" if torch.backends.mps.is_available() else "cpu")

    rows, excluded = [], defaultdict(lambda: defaultdict(int))
    for r in picks:
        key = (int(r["age"]) // 10 * 10, dr.RACES[int(r["race"])])
        src = dr.wild_path(r["file"])
        if src is None:
            excluded["no original"][key] += 1
            continue
        src_rgb = np.asarray(Image.open(src).convert("RGB"))
        official = dr.load_rgb(dr.CHIP_DIR / r["file"])
        ref = dr.gray(official)

        status, dlib_res, dlib_chip = dlib_match(rep, src_rgb, ref)
        if status == "multi-face not separated":
            excluded[status][key] += 1
            continue
        ours, _ = align.align(lm, src_rgb)
        if ours is None:
            excluded["no face (our pipeline)"][key] += 1
            continue
        w, _ = dr.register(ref, dr.gray(ours))
        if w is None:
            excluded["registration failed"][key] += 1
            continue
        dx, dy, rot, sc = dr.decompose(w)
        within = dlib_res is not None and (
            math.hypot(dlib_res[0], dlib_res[1]) <= dr.LIMIT_T and abs(dlib_res[2]) <= dr.LIMIT_R and abs(dlib_res[3]) <= dr.LIMIT_S
        )
        ages = age_model.predict(torch.stack([to_model_input(ours), to_model_input(official)])).tolist()
        rows.append({
            "file": r["file"], "key": key, "t": math.hypot(dx, dy), "rot": rot, "sc": sc,
            "ssim": dr.ssim128(ours, official),
            "s_ref": dr.ssim128(dlib_chip, official) if dlib_chip is not None else None,
            "age_ours": ages[0], "age_official": ages[1], "dlib_within": within,
        })

    return rows, excluded


def main(train_seed12=False):
    if train_seed12:
        # Same sample as align_dev.py --confirm (6-3-8): train seed 12, disjoint from seeds 10 and 11.
        import align_dev

        train = align_dev.train_rows()
        seed10 = {r["file"] for r in dr.sample(train, 100, 10)}
        seed11 = {r["file"] for r in dr.sample(train, 20, 11, exclude=seed10)}
        picks = dr.sample(train, 20, 12, exclude=seed10 | seed11)
        sample_label, out_name = "train seed 12 (script validation, 6-3-8 sample)", "alignment_check_train_seed12.csv"
    else:
        rows_val = dr.val_rows()
        seed0 = {r["file"] for r in dr.sample(rows_val, 20, 0)}
        picks = dr.sample(rows_val, 20, 1, exclude=seed0)
        sample_label, out_name = "val seed 1, seed 0 files excluded", "alignment_check_6-3_seed1.csv"
    rows, excluded = measure(picks)

    print(f"6-3 alignment check: our pipeline ({align.CONFIG['fit_name']}, MediaPipe CPU, represents the browser CPU path) vs official chips")
    print(f"sample: {sample_label}, up to 20 per decade x race: {len(picks)} drawn, {len(rows)} judged")
    drawn = Counter((int(r["age"]) // 10 * 10, dr.RACES[int(r["race"])]) for r in picks)
    judged = Counter(r["key"] for r in rows)
    print("  per cell (judged / drawn): " + ", ".join(f"{d}s {x}: {judged[(d, x)]}/{n}" for (d, x), n in sorted(drawn.items())))
    for reason, cells in excluded.items():
        print(f"  excluded ({reason}): {sum(cells.values())}  " + ", ".join(f"{d}s {x}: {n}" for (d, x), n in sorted(cells.items())))
    no_ref = sum(r["s_ref"] is None for r in rows)
    print(f"  pairs without dlib S_ref (no dlib face; kept for geometry and age, left out of SSIM): {no_ref}")

    geo_ok, ssim_ok, age_ok = judge(rows, "all judged pairs")
    print(f"\nRESULT (all judged pairs): geometry {'PASS' if geo_ok else 'FAIL'} (primary), "
          f"SSIM guard {'PASS' if ssim_ok else 'FAIL'}, MiVOLO age {'PASS' if age_ok else 'FAIL'}")

    sub = [r for r in rows if r["dlib_within"]]
    print("\nDIAGNOSTIC (not judged): pairs whose dlib reproduction is within all three 6-3-0 limits")
    judge(sub, "diagnostic subset")

    print("\nResidual by decade x race (reported only, not a criterion):")
    by_cell = defaultdict(list)
    for r in rows:
        by_cell[r["key"]].append(r)
    for (d, race), rs in sorted(by_cell.items()):
        t = np.array([r["t"] for r in rs])
        rot = np.abs([r["rot"] for r in rs])
        sc = np.abs([r["sc"] for r in rs])
        print(f"  {d}s {race:<7} n {len(rs):>3}  translation px median {np.median(t):.3f} p95 {np.percentile(t, 95):.3f}  "
              f"|rotation| deg median {np.median(rot):.3f} p95 {np.percentile(rot, 95):.3f}  "
              f"|scale| % median {np.median(sc):.3f} p95 {np.percentile(sc, 95):.3f}")

    print("\nMiVOLO age difference (ours - official) by race (reported only):")
    by_race = defaultdict(list)
    for r in rows:
        by_race[r["key"][1]].append(r["age_ours"] - r["age_official"])
    for race in dr.RACES:
        if by_race[race]:
            v = np.array(by_race[race])
            print(f"  {race:<7} n {len(v):>3}  mean |diff| {np.abs(v).mean():.3f}  mean signed {v.mean():+.3f}")

    print("\nMiVOLO age difference by decade x race (reported only):")
    cells = defaultdict(list)
    for r in rows:
        cells[r["key"]].append(r["age_ours"] - r["age_official"])
    for (d, race), v in sorted(cells.items()):
        v = np.array(v)
        print(f"  {d}s {race:<7} n {len(v):>3}  mean |diff| {np.abs(v).mean():.3f}  mean signed {v.mean():+.3f}")

    out = dr.OUT_DIR / out_name
    with open(out, "w") as f:
        f.write("file,decade,race,translation_px,rotation_deg,scale_pct,ssim,s_ref,age_ours,age_official,dlib_within\n")
        for r in rows:
            s_ref = "" if r["s_ref"] is None else f"{r['s_ref']:.4f}"
            f.write(f"{r['file']},{r['key'][0]},{r['key'][1]},{r['t']:.4f},{r['rot']:.4f},{r['sc']:.4f},"
                    f"{r['ssim']:.4f},{s_ref},{r['age_ours']:.3f},{r['age_official']:.3f},{int(r['dlib_within'])}\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-seed12", action="store_true", help="validate the script on the 6-3-8 train sample")
    main(parser.parse_args().train_seed12)
