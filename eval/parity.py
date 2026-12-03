"""Python-browser parity for the alignment pipeline (docs/model-plan.md 6-5).

Steps:
  1. --export   pick the 6-5 sample (val, seed 3, 30 originals, disjoint from the
                6-3 sample) and write them as lossless PNG plus a manifest to
                eval/results/parity/inputs/. Images stay local and are never committed.
  2. --python   run eval/align.py on those PNGs -> eval/results/parity/python_<fit>.npz
  3. Open eval/parity/index.html in each browser, run it (CPU delegate), save the JSON
     files it downloads into eval/results/parity/ as browser_*.json
  4. --compare  compare every browser_*.json made with the current pipeline (meta.pipeline
                == fit_name in align_config.json) with python_<fit>.npz against the 6-5
                criteria. Files from other pipelines are listed and skipped.
                Landmark criterion points are the points used for alignment (fit_regions).

Usage: .venv/bin/python eval/parity.py --export | --python | --compare
"""

import argparse
import base64
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import align  # noqa: E402
import dlib_reproduce as dr  # noqa: E402

OUT = align.ROOT / "eval/results/parity"
INPUTS = OUT / "inputs"
N, SEED = 30, 3
# 6-5 criteria (proposal): landmark diff / IOD median <= 0.5 %, max <= 2 %;
# crop mean abs pixel diff median <= 1 (one 8-bit level).
LM_MEDIAN, LM_MAX, CROP_MEDIAN = 0.005, 0.02, 1.0
FIT = align.CONFIG["fit_name"]
PY_NPZ = OUT / f"python_{FIT}.npz"


def export():
    import random

    rows = dr.val_rows()
    taken = {r["file"] for r in dr.sample(rows, 20, 0)}
    pool = sorted((r for r in rows if r["file"] not in taken and dr.wild_path(r["file"])), key=lambda r: r["file"])
    picks = random.Random(SEED).sample(pool, N)
    INPUTS.mkdir(parents=True, exist_ok=True)
    manifest = []
    for i, r in enumerate(picks):
        name = f"{i:03d}.png"
        Image.open(dr.wild_path(r["file"])).convert("RGB").save(INPUTS / name)
        manifest.append({"input": name, "source": r["file"]})
    (INPUTS / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"exported {len(manifest)} PNGs to {INPUTS}")


def run_python():
    manifest = json.loads((INPUTS / "manifest.json").read_text())
    lm = align.make_landmarker()
    names, crops, points = [], [], []
    for m in manifest:
        rgb = np.asarray(Image.open(INPUTS / m["input"]).convert("RGB"))
        crop, pts = align.align(lm, rgb)
        names.append(m["input"])
        crops.append(crop if crop is not None else np.zeros((200, 200, 3), np.uint8))
        points.append(pts if pts is not None else np.full((478, 2), np.nan))
    np.savez(PY_NPZ, names=names, crops=np.stack(crops), points=np.stack(points))
    print(f"python ({FIT}): {sum(not np.isnan(p).any() for p in points)} of {len(names)} faces -> {PY_NPZ}")


def compare():
    py = np.load(PY_NPZ)
    index = {n: i for i, n in enumerate(py["names"])}
    for path in sorted(OUT.glob("browser_*.json")):
        data = json.loads(path.read_text())
        meta = data["meta"]
        if meta.get("pipeline") != FIT:
            print(f"\n{path.name}: skipped, pipeline {meta.get('pipeline', 'S0 (two eyes, before 6-3-8)')} != current {FIT}")
            continue
        if not meta.get("templateHashOk"):
            print(f"\n{path.name}: skipped, template hash mismatch")
            continue
        print(f"\n{path.name}: delegate {meta['delegate']}, tasks-vision {meta['tasksVision']}, model hash ok {meta['modelHashOk']}")
        print(f"  {meta['userAgent']}")
        lm_eye, lm_all, crop_mad, missing = [], [], [], 0
        for img in data["images"]:
            i = index[img["name"]]
            p = py["points"][i]
            if img["landmarks"] is None or np.isnan(p).any():
                missing += 1
                continue
            b = np.array(img["landmarks"], dtype=np.float64)
            left, right = align.eye_centers(p)
            iod = np.linalg.norm(right - left)
            d = np.linalg.norm(b - p, axis=1) / iod
            lm_eye.append(d[align.FIT_IDX].max())
            lm_all.append(np.median(d))
            crop = np.frombuffer(base64.b64decode(img["crop"]), np.uint8).reshape(200, 200, 3)
            crop_mad.append(np.abs(crop.astype(int) - py["crops"][i].astype(int)).mean())
        if not lm_eye:
            print("  no comparable images")
            continue
        lm_eye, crop_mad = np.array(lm_eye), np.array(crop_mad)
        ok = np.median(lm_eye) <= LM_MEDIAN and lm_eye.max() <= LM_MAX and np.median(crop_mad) <= CROP_MEDIAN
        print(f"  compared {len(lm_eye)}, missing on either side {missing}")
        print(f"  fit-point landmark diff / IOD ({len(align.FIT_IDX)} points, max per image): median {np.median(lm_eye) * 100:.3f} % (<= {LM_MEDIAN * 100}), max {lm_eye.max() * 100:.3f} % (<= {LM_MAX * 100})")
        print(f"  all-landmark diff / IOD (median per image), median over images: {np.median(lm_all) * 100:.3f} % (reported only)")
        print(f"  crop mean abs pixel diff: median {np.median(crop_mad):.3f} (<= {CROP_MEDIAN}), max {crop_mad.max():.3f}")
        print(f"  RESULT: {'PASS' if ok else 'FAIL'}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--export", action="store_true")
    g.add_argument("--python", action="store_true")
    g.add_argument("--compare", action="store_true")
    a = p.parse_args()
    export() if a.export else run_python() if a.python else compare()
