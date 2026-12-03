"""Parity of eval/arcface.py (onnxruntime only) with the official insightface package
(docs/model-plan.md 4-7-1, 4-7-2). Real val faces only; no generator output is read.

Steps:
  1. --ours      (project .venv) pick the sample (val, seed 20, 30 images, 128 px path of
                 ml/data.py converted to BGR uint8), run eval/arcface.py, and write
                 eval/results/arcface_parity/inputs.npz and ours.npz (not committed).
  2. --official  (temporary venv outside the project, insightface installed there only)
                 run insightface FaceAnalysis on the same inputs -> official.npz.
                 Needs --pack, the directory holding the unzipped buffalo_l pack.
  3. --compare   (project .venv) compare against the criteria fixed before running and
                 write the summary to eval/arcface_parity_result.txt (committed).

Usage:
  .venv/bin/python eval/arcface_parity.py --ours
  <tmp venv>/bin/python eval/arcface_parity.py --official --pack <dir>/buffalo_l
  .venv/bin/python eval/arcface_parity.py --compare
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "eval/results/arcface_parity"
RESULT_TXT = ROOT / "eval/arcface_parity_result.txt"
N, SEED = 30, 20
# Criteria fixed before the first run (4-7-2).
KPS_MAX_PX = 0.01
EMB_COS_MIN = 0.9999
SIM_MAX_DIFF = 1e-3


def run_ours():
    import random

    sys.path.insert(0, str(ROOT / "ml"))
    sys.path.insert(0, str(ROOT / "eval"))
    import arcface
    from data import UTKFace

    ds = UTKFace("val")
    idx = sorted(random.Random(SEED).sample(range(len(ds)), N))
    names = [ds.rows[i]["file"] for i in idx]
    images = np.stack([arcface.to_bgr_uint8(ds[i][0].numpy()) for i in idx])
    model = arcface.ArcFace()
    embs, kpss, scores, found = [], [], [], []
    for img in images:
        emb, kps, score = model.embed(img)
        found.append(emb is not None)
        embs.append(emb if emb is not None else np.full(512, np.nan, np.float32))
        kpss.append(kps if kps is not None else np.full((5, 2), np.nan, np.float32))
        scores.append(score)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "inputs.npz", names=names, images=images)
    np.savez(OUT / "ours.npz", emb=np.stack(embs), kps=np.stack(kpss), score=np.array(scores), found=np.array(found))
    print(f"ours: {sum(found)} of {N} faces -> {OUT / 'ours.npz'}")


def run_official(pack):
    import cv2
    import insightface
    import onnxruntime
    from insightface.app import FaceAnalysis

    data = np.load(OUT / "inputs.npz")
    app = FaceAnalysis(name=str(Path(pack).resolve()), allowed_modules=["detection", "recognition"],
                       providers=["CPUExecutionProvider"])
    # No det_size: the insightface 2.1 default sizes (128, 128) and (640, 640), as in eval/arcface.py.
    app.prepare(ctx_id=-1)
    embs, kpss, scores, found = [], [], [], []
    for img in data["images"]:
        faces = app.get(np.ascontiguousarray(img))
        found.append(len(faces) > 0)
        if faces:
            embs.append(faces[0].embedding.astype(np.float32))
            kpss.append(faces[0].kps.astype(np.float32))
            scores.append(float(faces[0].det_score))
        else:
            embs.append(np.full(512, np.nan, np.float32))
            kpss.append(np.full((5, 2), np.nan, np.float32))
            scores.append(float("nan"))
    versions = {"insightface": insightface.__version__, "onnxruntime": onnxruntime.__version__,
                "opencv": cv2.__version__, "numpy": np.__version__}
    try:
        import skimage

        versions["scikit-image"] = skimage.__version__
    except ImportError:
        pass
    np.savez(OUT / "official.npz", emb=np.stack(embs), kps=np.stack(kpss), score=np.array(scores),
             found=np.array(found), versions=json.dumps(versions))
    print(f"official: {sum(found)} of {len(found)} faces, {versions} -> {OUT / 'official.npz'}")


def compare():
    import cv2
    import onnxruntime

    ours, off = np.load(OUT / "ours.npz"), np.load(OUT / "official.npz")
    names = np.load(OUT / "inputs.npz")["names"]
    lines = [
        "ArcFace parity: eval/arcface.py (onnxruntime only) vs official insightface FaceAnalysis",
        f"sample: val, seed {SEED}, {len(names)} images, 128 px path of ml/data.py as BGR uint8; buffalo_l det_10g + w600k_r50, default det sizes 128 and 640, CPU",
        f"ours: onnxruntime {onnxruntime.__version__}, opencv {cv2.__version__}, numpy {np.__version__}",
        f"official: {json.loads(str(off['versions']))}",
    ]
    same_found = np.array_equal(ours["found"], off["found"])
    both = ours["found"] & off["found"]
    lines.append(f"faces found: ours {int(ours['found'].sum())}, official {int(off['found'].sum())}, same outcome on every image: {same_found}")
    kps_diff = np.abs(ours["kps"][both] - off["kps"][both]).max()
    score_diff = np.abs(ours["score"][both] - off["score"][both]).max()
    cos = np.array([np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)) for a, b in zip(ours["emb"][both], off["emb"][both])])
    emb_diff = np.abs(ours["emb"][both] - off["emb"][both]).max()

    def sims(e):
        e = e / np.linalg.norm(e, axis=1, keepdims=True)
        return e @ e.T

    s_ours, s_off = sims(ours["emb"][both]), sims(off["emb"][both])
    iu = np.triu_indices(int(both.sum()), 1)
    sim_diff = np.abs(s_ours[iu] - s_off[iu]).max()
    ok = same_found and kps_diff <= KPS_MAX_PX and cos.min() >= EMB_COS_MIN and sim_diff <= SIM_MAX_DIFF
    lines += [
        f"keypoints: max abs diff {kps_diff:.6f} px (<= {KPS_MAX_PX})",
        f"detection score: max abs diff {score_diff:.2e} (reported only)",
        f"embedding: cosine(ours, official) min {cos.min():.8f} (>= {EMB_COS_MIN}), max abs element diff {emb_diff:.2e} (reported only)",
        f"pairwise cosine similarity over {len(iu[0])} pairs: max abs diff {sim_diff:.2e} (<= {SIM_MAX_DIFF})",
        f"pairwise similarity range (ours, reported only): min {s_ours[iu].min():.4f}, median {np.median(s_ours[iu]):.4f}, max {s_ours[iu].max():.4f}",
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
