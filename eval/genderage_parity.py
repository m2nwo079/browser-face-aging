"""Parity of ArcFace.gender_age() in eval/arcface.py (onnxruntime only) with the official insightface
package (docs/model-plan.md 10-30-1). Criteria fixed before the first run.

Sample: the 30 real val faces of eval/arcface_parity.py (seed 20), plus the same 30 faces made 65 by
v2 30k (ml/outputs/onnx/hrfae_v2_kaggle_s030000.onnx), 60 images. Test is never used.

Usage:
  .venv/bin/python eval/genderage_parity.py --ours
  <tmp venv>/bin/python eval/genderage_parity.py --official --pack <dir>/buffalo_l
  .venv/bin/python eval/genderage_parity.py --compare
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "eval/results/genderage_parity"
RESULT_TXT = ROOT / "eval/genderage_parity_result.txt"
N, SEED, TARGET = 30, 20, 65
GEN_MODEL = ROOT / "ml/outputs/onnx/hrfae_v2_kaggle_s030000.onnx"
# Criteria fixed before the first run (10-30-1).
BOX_MAX_PX = 0.01
RAW_MAX_DIFF = 1e-4


def run_ours():
    import random

    import onnxruntime as ort

    sys.path.insert(0, str(ROOT / "ml"))
    sys.path.insert(0, str(ROOT / "eval"))
    import age as age_mod
    import arcface
    from data import UTKFace

    ds = UTKFace("val")
    idx = sorted(random.Random(SEED).sample(range(len(ds)), N))
    sess = ort.InferenceSession(str(GEN_MODEL), providers=["CPUExecutionProvider"])
    age = np.array([age_mod.normalize(TARGET)], dtype=np.float32)
    real = [ds[i][0].numpy() for i in idx]
    gen = [sess.run(["output"], {"image": x[None], "age": age})[0][0] for x in real]
    names = [ds.rows[i]["file"] for i in idx] + [f"v2_30k_t{TARGET}_" + ds.rows[i]["file"] for i in idx]
    images = np.stack([arcface.to_bgr_uint8(x) for x in real + gen])
    model = arcface.ArcFace()
    res = [model.gender_age(img) for img in images]
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "inputs.npz", names=names, images=images)
    save(OUT / "ours.npz", res)
    print(f"ours: {sum(r[0] is not None for r in res)} of {len(res)} faces -> {OUT / 'ours.npz'}")


def save(path, res, **extra):
    found = np.array([r[0] is not None for r in res])
    np.savez(path, found=found,
             gender=np.array([r[0] if r[0] is not None else -1 for r in res]),
             age=np.array([r[1] if r[1] is not None else -1 for r in res]),
             raw=np.stack([r[2] if r[2] is not None else np.full(3, np.nan, np.float32) for r in res]),
             box=np.stack([r[3] if r[3] is not None else np.full(4, np.nan) for r in res]), **extra)


def run_official(pack):
    import cv2
    import insightface
    import onnxruntime
    from insightface.app import FaceAnalysis

    data = np.load(OUT / "inputs.npz")
    app = FaceAnalysis(name=str(Path(pack).resolve()), allowed_modules=["detection", "genderage"],
                       providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=-1)
    ga = app.models["genderage"]
    # Record the raw output of the official Attribute.get by wrapping its session.
    raw_out = {}
    real_run = ga.session.run

    def run(names, feed):
        out = real_run(names, feed)
        raw_out["pred"] = out[0][0].astype(np.float32)
        return out

    ga.session.run = run
    res = []
    for img in data["images"]:
        faces = app.get(np.ascontiguousarray(img))
        if faces:
            f = faces[0]
            res.append((int(f.gender), int(f.age), raw_out["pred"], f.bbox.astype(np.float64)))
        else:
            res.append((None, None, None, None))
    versions = {"insightface": insightface.__version__, "onnxruntime": onnxruntime.__version__,
                "opencv": cv2.__version__, "numpy": np.__version__}
    try:
        import skimage

        versions["scikit-image"] = skimage.__version__
    except ImportError:
        pass
    save(OUT / "official.npz", res, versions=json.dumps(versions))
    print(f"official: {sum(r[0] is not None for r in res)} of {len(res)} faces, {versions}")


def compare():
    import cv2
    import onnxruntime

    ours, off = np.load(OUT / "ours.npz"), np.load(OUT / "official.npz")
    n = len(ours["found"])
    same_found = np.array_equal(ours["found"], off["found"])
    both = ours["found"] & off["found"]
    box_diff = np.abs(ours["box"][both] - off["box"][both]).max()
    raw_diff = np.abs(ours["raw"][both] - off["raw"][both]).max()
    gender_same = bool(np.array_equal(ours["gender"][both], off["gender"][both]))
    age_same = float((ours["age"][both] == off["age"][both]).mean())
    ok = same_found and box_diff <= BOX_MAX_PX and raw_diff <= RAW_MAX_DIFF and gender_same
    lines = [
        "genderage parity: eval/arcface.py gender_age() (onnxruntime only) vs official insightface FaceAnalysis",
        f"sample: {N} real val faces (seed {SEED}, as eval/arcface_parity.py) + the same faces at target {TARGET} by v2 30k; buffalo_l det_10g + genderage, CPU",
        f"ours: onnxruntime {onnxruntime.__version__}, opencv {cv2.__version__}, numpy {np.__version__}",
        f"official: {json.loads(str(off['versions']))}",
        f"faces found: ours {int(ours['found'].sum())}, official {int(off['found'].sum())} of {n}, same outcome on every image: {same_found}",
        f"box: max abs diff {box_diff:.6f} px (<= {BOX_MAX_PX})",
        f"raw genderage output: max abs diff {raw_diff:.2e} (<= {RAW_MAX_DIFF})",
        f"gender: identical on every detected image: {gender_same}",
        f"integer age identical (reported only): {age_same:.3f}",
        f"RESULT: {'PASS' if ok else 'FAIL'}",
    ]
    text = "\n".join(lines) + "\n"
    RESULT_TXT.write_text(text)
    print(text + f"wrote {RESULT_TXT}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--ours", action="store_true")
    g.add_argument("--official", action="store_true")
    g.add_argument("--compare", action="store_true")
    p.add_argument("--pack", help="unzipped buffalo_l directory (--official only)")
    a = p.parse_args()
    if a.ours:
        run_ours()
    elif a.official:
        run_official(a.pack)
    else:
        compare()
