"""Regressor exploitation check (docs/model-plan.md 10-22). Diagnosis only; changes no verdict.

Hypothesis: the generator lowers the training age loss by fooling the frozen training-loss
regressor (ml/age_regressor.py) instead of aging faces, so a higher age weight under-ages more
when read by the MiVOLO evaluator.

Sample: the 10-13 sample (val main set, harness pick(), seed 0, 10 per decade x race cell, 287
images, 15 frames 20-89). Test is never used. For each model the frames are regenerated with its
ONNX model and read by both the regressor and MiVOLO. MiVOLO readings are compared with the
selection run's per-frame CSV to confirm these are the frames the gates saw.

Frames reported: aging frames in the training range (target >= source age, target <= 69), the G5
frame set. Per target: median regressor and median MiVOLO reading. Per decade 30s-60s: the mean
over that decade's targets. Control: both models on the real input faces, per label decade.

Rule, fixed before running: a (model, decade) shows the pattern when |regressor - target| <= 3.0
and MiVOLO - target <= -3.0 (3.0 years is the G5 tolerance). A model shows it when at least 3 of
its 4 decades do. The hypothesis is supported when both weight-10 checkpoints show it; otherwise
it is recorded as not supported.

Also saves side-by-side PNGs (input, then each model at target 65 in MODELS order) for 10 inputs
aged 20-39 from the sample, two per race, picked with seed 0. No text on the images.

Usage: .venv/bin/python eval/regressor_check.py [--max-images N --out DIR]   (N > 0: quick check)
"""

import argparse
import csv
import random
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ml"))
sys.path.insert(0, str(ROOT / "eval"))
import age as age_mod  # noqa: E402
from age_eval import MivoloAge  # noqa: E402
from data import UTKFace  # noqa: E402
from harness import pick, read_list  # noqa: E402
from hrfae_train import REGRESSOR_9_6, REGRESSOR_9_6_SHA256, load_regressor  # noqa: E402
from human_check_65 import to_png  # noqa: E402

RESULTS = ROOT / "eval/results"
ONNX = ROOT / "ml/outputs/onnx"
# (name, ONNX model, per-frame CSV written by the selection run on the same sample)
MODELS = [
    ("w1 16k", ONNX / "hrfae_kaggle_s016000.onnx",
     RESULTS / "hrfae_selection/csv_10-13/hrfae_kaggle_s016000_val_per_frame.csv"),
    ("w3 28k", ONNX / "hrfae_age3_kaggle_s028000.onnx", RESULTS / "hrfae_age3_kaggle_s028000_val_per_frame.csv"),
    ("w10 16k", ONNX / "hrfae_age10_kaggle_s016000.onnx", RESULTS / "hrfae_age10_kaggle_s016000_val_per_frame.csv"),
    ("w10 28k", ONNX / "hrfae_age10_kaggle_s028000.onnx", RESULTS / "hrfae_age10_kaggle_s028000_val_per_frame.csv"),
]
RACES = ["White", "Black", "Asian", "Indian", "Others"]
FRAMES, LIMIT, SEED = 15, 10, 0
TRAIN_MAX = 69
DECADES = [30, 40, 50, 60]
TOL = 3.0
SIDE_TARGET, SIDE_PER_RACE = 65, 2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-images", type=int, default=0, help="quick check on the first N sampled images")
    parser.add_argument("--out", default=str(RESULTS / "regressor_check"))
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    reg = load_regressor(REGRESSOR_9_6, dev, REGRESSOR_9_6_SHA256)
    mivolo = MivoloAge(device=dev)
    ds = UTKFace("val", exclude=read_list(ROOT / "eval/lists/main_exclusions.csv", "val"))
    idx = pick(ds, LIMIT, SEED)
    if args.max_images:
        idx = idx[:args.max_images]
    ages = np.linspace(age_mod.AGE_MIN, age_mod.AGE_MAX, FRAMES)
    targets = [np.array([age_mod.normalize(float(a))], dtype=np.float32) for a in ages]
    side_age = np.array([age_mod.normalize(SIDE_TARGET)], dtype=np.float32)

    def read(batch):
        x = torch.from_numpy(batch)
        with torch.no_grad():
            r = reg(x.to(dev)).flatten().cpu().numpy()
        return r, mivolo.predict(x).numpy()

    # Side-by-side inputs: sources 20-39 in the sample, two per race, seed 0.
    rng = random.Random(SEED)
    side = []
    for race in range(len(RACES)):
        pool = sorted((i for i in idx if 20 <= int(ds.rows[i]["age"]) <= 39 and int(ds.rows[i]["race"]) == race),
                      key=lambda i: ds.rows[i]["file"])
        side += rng.sample(pool, min(SIDE_PER_RACE, len(pool)))
    side_tiles = {i: [] for i in side}

    rows, report = [], []
    images = {i: ds[i][0].unsqueeze(0).numpy() for i in idx}
    real = np.concatenate([images[i] for i in idx])
    real_reg, real_miv = read(real)
    for name, model, csv_path in MODELS:
        sess = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
        with open(csv_path) as f:
            gate_pred = {(r["file"], round(float(r["target_age"]), 3)): float(r["pred_age"]) for r in csv.DictReader(f)}
        worst = 0.0
        for i in idx:
            src, file = int(ds.rows[i]["age"]), ds.rows[i]["file"]
            frames = np.concatenate([sess.run(["output"], {"image": images[i], "age": t})[0] for t in targets])
            r, m = read(frames)
            for a, rv, mv in zip(ages, r, m):
                worst = max(worst, abs(mv - gate_pred[(file, round(float(a), 3))]))
                rows.append((name, file, src, int(ds.rows[i]["race"]), float(a), float(rv), float(mv)))
            if i in side_tiles:
                side_tiles[i].append(sess.run(["output"], {"image": images[i], "age": side_age})[0][0])
        report.append(f"{name}: {model.name}, MiVOLO max |difference| vs selection CSV {worst:.4f} y")

    with open(out / "frames.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "file", "source_age", "race", "target_age", "regressor", "mivolo"])
        w.writerows(rows)

    report.append(f"\nGenerated aging frames (target >= source, target <= {TRAIN_MAX}); per target median, "
                  f"per decade mean over targets. Pattern: |reg - target| <= {TOL} and MiVOLO - target <= -{TOL}.")
    report.append(f"{'model':8} {'decade':>6} {'targets':>7} {'target':>7} {'regressor':>9} {'MiVOLO':>7} "
                  f"{'reg-tgt':>8} {'MiV-tgt':>8} {'reg-MiV':>8} pattern")
    shown = {}
    for name, _, _ in MODELS:
        per_t = {}
        for m, _, src, _, t, rv, mv in rows:
            if m == name and src <= t <= TRAIN_MAX:
                per_t.setdefault(t, ([], []))
                per_t[t][0].append(rv)
                per_t[t][1].append(mv)
        hits = 0
        for d in DECADES:
            ts = [t for t in sorted(per_t) if int(t) // 10 * 10 == d]
            if not ts:
                report.append(f"{name:8} {d:>5}s  no frames")
                continue
            tgt = float(np.mean(ts))
            rv = float(np.mean([np.median(per_t[t][0]) for t in ts]))
            mv = float(np.mean([np.median(per_t[t][1]) for t in ts]))
            hit = abs(rv - tgt) <= TOL and mv - tgt <= -TOL
            hits += hit
            n = min(len(per_t[t][0]) for t in ts)
            report.append(f"{name:8} {d:>5}s {len(ts):>7} {tgt:7.1f} {rv:9.1f} {mv:7.1f} {rv - tgt:+8.1f} "
                          f"{mv - tgt:+8.1f} {rv - mv:+8.1f} {'yes' if hit else 'no'} (min n {n})")
        shown[name] = hits >= 3
        report.append(f"{name:8} pattern in {hits} of {len(DECADES)} decades -> {'shows' if shown[name] else 'does not show'}")

    report.append("\nControl: real input faces, per label decade (median reading, median label).")
    report.append(f"{'decade':>6} {'n':>4} {'label':>6} {'regressor':>9} {'MiVOLO':>7} {'reg-label':>9} {'MiV-label':>9} {'reg-MiV':>8}")
    labels = np.array([int(ds.rows[i]["age"]) for i in idx])
    for d in [20] + DECADES:
        sel = labels // 10 * 10 == d
        if sel.sum():
            lab, rv, mv = np.median(labels[sel]), np.median(real_reg[sel]), np.median(real_miv[sel])
            report.append(f"{d:>5}s {int(sel.sum()):>4} {lab:6.1f} {rv:9.1f} {mv:7.1f} {rv - lab:+9.1f} {mv - lab:+9.1f} {rv - mv:+8.1f}")

    w10 = [n for n, _, _ in MODELS if n.startswith("w10")]
    verdict = all(shown[n] for n in w10)
    report.append(f"\nHypothesis (regressor exploitation): {'SUPPORTED' if verdict else 'NOT SUPPORTED'} "
                  f"(weight-10 checkpoints showing the pattern: {sum(shown[n] for n in w10)} of {len(w10)})")

    report.append(f"\nSide-by-side PNGs at target {SIDE_TARGET}: {len(side)} files, columns input, "
                  + ", ".join(n for n, _, _ in MODELS) + " (source files in side_by_side_key.csv)")
    gap = np.ones((3, 128, 4), dtype=np.float32)
    with open(out / "side_by_side_key.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["png", "file"])
        for k, i in enumerate(side, 1):
            tiles = [images[i][0]] + side_tiles[i]
            strip = np.concatenate(sum(([t, gap] for t in tiles), [])[:-1], axis=2)
            to_png(strip, out / f"side_by_side_{k:02d}.png")
            w.writerow([f"side_by_side_{k:02d}.png", ds.rows[i]["file"]])

    text = "\n".join(report) + "\n"
    (out / "report.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
