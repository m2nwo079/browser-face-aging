"""Regressor input transforms and a spectral artifact metric (docs/model-plan.md 10-23). Diagnosis only.

Models: v1 16k (weight 1), w3 28k, w10 28k. Sample: the 10-13 sample (val main set, harness pick(),
seed 0, 10 per decade x race cell, 287 images, 15 frames). Test is never used.

Part 1, transforms before the frozen training-loss regressor. Settings, fixed before measuring:
  blur    Gaussian, kernel 5, sigma 1.0
  downup  bilinear with antialias 128 -> 64 -> 128
  shift   translate (+3, +3) px with reflect padding
  jpeg    PIL JPEG quality 75 round trip
Generated frames: the G5 frame set (target >= source age, target <= 69); per target the median
regressor reading, per decade 30s-60s the mean over targets. MiVOLO readings come from
eval/results/regressor_check/frames.csv (same frames, 10-22); the untransformed regressor
reading must match that file. Real faces: the 287 input images, median per label decade 20s-60s.
Rule, fixed before measuring: gap = regressor - MiVOLO on generated frames. A transform pulls for
a (model, decade) when gap_transformed <= 0.75 * gap_plain (closes at least 25%), and for a model
when it pulls in at least 3 of 4 decades. Real faces stay put when |median transformed - median
plain| <= 1.0 y in every label decade 20s-60s. A transform is "likely to help in training" when
it pulls for all three models and real faces stay put.

Part 2, spectral artifact metrics per image (luminance Y = 0.299R + 0.587G + 0.114B, mean
removed, 2D Hann window, power spectrum, radial frequency r in cycles/pixel):
  hf      power at r > 0.25 / power at r > 0.02
  peak    max over 0.1 <= r <= 0.5 of power / median power of its integer radius ring
          (sharp off-ring peaks = periodic, directional texture such as hatching)
  chroma  hf computed on R - G instead of Y (color fringing); undefined (excluded) for grayscale images
Generated frames: every frame with target <= 69 (both directions). Real references: the 287
sample inputs and all real val main faces. Reported: median and p95 per group, and the share of
generated frames above the real val main p99, overall and per race.

Usage: .venv/bin/python eval/artifact_check.py [--max-images N --out DIR] [--regressor CKPT]   (N > 0: quick check)

--regressor (10-24) reads with a retrained regressor; the 10-22 consistency check is then skipped, and
the 10-24 rule (real faces within 1.0 y in every decade under blur and downup) is printed.
"""

import argparse
import csv
import io
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ml"))
sys.path.insert(0, str(ROOT / "eval"))
import age as age_mod  # noqa: E402
from data import UTKFace  # noqa: E402
from age_regressor import AgeRegressor, blur, downup  # noqa: E402
from harness import pick, read_list  # noqa: E402
from hrfae_train import REGRESSOR, load_regressor, sha256  # noqa: E402

RESULTS = ROOT / "eval/results"
ONNX = ROOT / "ml/outputs/onnx"
MODELS = [("w1 16k", ONNX / "hrfae_kaggle_s016000.onnx"),
          ("w3 28k", ONNX / "hrfae_age3_kaggle_s028000.onnx"),
          ("w10 28k", ONNX / "hrfae_age10_kaggle_s028000.onnx")]
MIVOLO_FRAMES = RESULTS / "regressor_check/frames.csv"
RACES = ["White", "Black", "Asian", "Indian", "Others"]
FRAMES, LIMIT, SEED = 15, 10, 0
TRAIN_MAX = 69
DECADES = [30, 40, 50, 60]
REAL_DECADES = [20, 30, 40, 50, 60]
PULL, PULL_DECADES, REAL_TOL = 0.75, 3, 1.0
SHIFT, JPEG_Q = 3, 75


def jpeg(x):
    out = []
    for img in x:
        u8 = ((img.clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).numpy()
        buf = io.BytesIO()
        Image.fromarray(u8).save(buf, "JPEG", quality=JPEG_Q)
        back = np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"), dtype=np.float32)
        out.append(torch.from_numpy(back / 127.5 - 1).permute(2, 0, 1))
    return torch.stack(out)


TRANSFORMS = {
    "plain": lambda x: x,
    "blur": blur,
    "downup": downup,
    "shift": lambda x: F.pad(x, (SHIFT, 0, SHIFT, 0), mode="reflect")[:, :, :128, :128],
    "jpeg": jpeg,
}

# Spectral grid, shared by all images.
_f = np.fft.fftshift(np.fft.fftfreq(128))
R = np.hypot(*np.meshgrid(_f, _f, indexing="ij"))
RING = np.rint(R * 128).astype(int)
HANN = np.outer(np.hanning(128), np.hanning(128))
BAND = (R >= 0.1) & (R <= 0.5)


def power(channel):
    c = (channel - channel.mean()) * HANN
    return np.abs(np.fft.fftshift(np.fft.fft2(c))) ** 2


def hf(p):
    # NaN when the channel is flat (R - G of a grayscale photo); excluded from chroma statistics.
    total = p[R > 0.02].sum()
    return float(p[R > 0.25].sum() / total) if total > 0 else float("nan")


def peak(p):
    norm = np.zeros_like(p)
    for k in np.unique(RING[BAND]):
        ring = RING == k
        norm[ring] = p[ring] / np.median(p[ring])
    return float(norm[BAND].max())


def metrics(img):
    """img: [3,128,128] in [-1, 1] -> (hf, peak, chroma)."""
    y = power(0.299 * img[0] + 0.587 * img[1] + 0.114 * img[2])
    return hf(y), peak(y), hf(power(img[0] - img[1]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-images", type=int, default=0, help="quick check on the first N sampled images")
    parser.add_argument("--out", default=str(RESULTS / "artifact_check"))
    parser.add_argument("--regressor", default=None,
                        help="another regressor checkpoint (10-24 retrained); default: the pinned 9-6 regressor")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    if args.regressor:
        reg = AgeRegressor(pretrained=False)
        reg.load_state_dict(torch.load(args.regressor, map_location="cpu", weights_only=True)["model"])
        reg = reg.eval().requires_grad_(False).to(dev)
        reg_note = f"regressor {args.regressor} sha256 {sha256(args.regressor)} (not the pinned 9-6 regressor)"
    else:
        reg = load_regressor(REGRESSOR, dev)
        reg_note = f"regressor {REGRESSOR.name} sha256 {sha256(REGRESSOR)} (pinned 9-6)"
    ds = UTKFace("val", exclude=read_list(ROOT / "eval/lists/main_exclusions.csv", "val"))
    idx = pick(ds, LIMIT, SEED)
    if args.max_images:
        idx = idx[:args.max_images]
    ages = np.linspace(age_mod.AGE_MIN, age_mod.AGE_MAX, FRAMES)
    targets = [np.array([age_mod.normalize(float(a))], dtype=np.float32) for a in ages]
    with open(MIVOLO_FRAMES) as f:
        miv = {(r["model"], r["file"], round(float(r["target_age"]), 3)): (float(r["mivolo"]), float(r["regressor"]))
               for r in csv.DictReader(f)}

    def read_all(x):
        """{transform: regressor readings} for a float tensor batch."""
        res = {}
        with torch.no_grad():
            for name, t in TRANSFORMS.items():
                res[name] = reg(t(x).to(dev)).flatten().cpu().numpy()
        return res

    report, rows = [reg_note], []
    images = {i: ds[i][0] for i in idx}
    real = torch.stack([images[i] for i in idx])
    real_reg = read_all(real)
    real_metrics = np.array([metrics(images[i].numpy()) for i in idx])
    labels = np.array([int(ds.rows[i]["age"]) for i in idx])

    gen_metrics = {}
    for name, model in MODELS:
        sess = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
        worst, mets = 0.0, []
        for i in idx:
            src, file, race = int(ds.rows[i]["age"]), ds.rows[i]["file"], int(ds.rows[i]["race"])
            x = images[i].unsqueeze(0).numpy()
            frames = np.concatenate([sess.run(["output"], {"image": x, "age": t})[0] for t in targets])
            r = read_all(torch.from_numpy(frames))
            for k, a in enumerate(ages):
                m_val, r_ref = miv[(name, file, round(float(a), 3))]
                if not args.regressor:
                    worst = max(worst, abs(r["plain"][k] - r_ref))
                rows.append((name, file, src, race, float(a), m_val) + tuple(float(r[t][k]) for t in TRANSFORMS))
                if a <= TRAIN_MAX:
                    mets.append((race,) + metrics(frames[k]))
        gen_metrics[name] = mets
        check = "n/a (different regressor)" if args.regressor else f"{worst:.4f} y"
        report.append(f"{name}: {model.name}, untransformed regressor max |difference| vs 10-22 frames.csv {check}")

    with open(out / "frames.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "file", "source_age", "race", "target_age", "mivolo", *[f"reg_{t}" for t in TRANSFORMS]])
        w.writerows(rows)

    # Part 1: generated frames.
    names = list(TRANSFORMS)
    report.append(f"\nPART 1. Regressor - MiVOLO gap on generated aging frames (target <= {TRAIN_MAX}), per decade; "
                  f"pull = gap_t <= {PULL} * gap_plain")
    report.append(f"{'model':8} {'decade':>6} {'MiVOLO':>7} " + " ".join(f"{t:>14}" for t in names))
    pulls = {t: {} for t in names[1:]}
    for name, _ in MODELS:
        per_t = {}
        for m, _, src, _, a, mv, *regs in rows:
            if m == name and src <= a <= TRAIN_MAX:
                per_t.setdefault(a, []).append((mv, *regs))
        hits = {t: 0 for t in names[1:]}
        for d in DECADES:
            ts = [a for a in sorted(per_t) if int(a) // 10 * 10 == d]
            med = np.mean([np.median(np.array(per_t[a]), axis=0) for a in ts], axis=0)
            mv, gaps = med[0], {t: med[1 + j] - med[0] for j, t in enumerate(names)}
            cells = []
            for t in names:
                mark = ""
                if t != "plain":
                    ok = gaps[t] <= PULL * gaps["plain"]
                    hits[t] += ok
                    mark = " P" if ok else ""
                cells.append(f"{med[1 + names.index(t)]:5.1f} ({gaps[t]:+5.1f}){mark:2}")
            report.append(f"{name:8} {d:>5}s {mv:7.1f} " + " ".join(f"{c:>14}" for c in cells))
        for t in names[1:]:
            pulls[t][name] = hits[t] >= PULL_DECADES
        report.append(f"{name:8} pulls in >= {PULL_DECADES} of 4 decades: "
                      + ", ".join(f"{t} {'yes' if pulls[t][name] else 'no'} ({hits[t]})" for t in names[1:]))
    report.append("(cells: regressor reading (regressor - MiVOLO); P = pulls)")

    report.append(f"\nReal input faces, regressor median per label decade; transformed - plain must stay within {REAL_TOL} y")
    report.append(f"{'decade':>6} {'n':>4} {'label':>6} " + " ".join(f"{t:>12}" for t in names))
    stay = {t: True for t in names[1:]}
    for d in REAL_DECADES:
        sel = labels // 10 * 10 == d
        if not sel.sum():
            continue
        plain = np.median(real_reg["plain"][sel])
        cells = [f"{plain:6.1f}"]
        for t in names[1:]:
            delta = np.median(real_reg[t][sel]) - plain
            stay[t] &= abs(delta) <= REAL_TOL
            cells.append(f"{delta:+6.2f}")
        report.append(f"{d:>5}s {int(sel.sum()):>4} {np.median(labels[sel]):6.1f} " + " ".join(f"{c:>12}" for c in cells))
    report.append("(plain column: reading; other columns: transformed - plain)")
    report.append("\nVerdict per transform (rule fixed before measuring):")
    for t in names[1:]:
        likely = all(pulls[t].values()) and stay[t]
        report.append(f"  {t:7} pulls for {sum(pulls[t].values())} of 3 models, real faces stay within {REAL_TOL} y: "
                      f"{'yes' if stay[t] else 'no'} -> {'LIKELY TO HELP' if likely else 'not supported'}")
    report.append(f"10-24 rule, training transforms blur and downup: real faces within {REAL_TOL} y in every decade: "
                  f"{'PASS' if stay['blur'] and stay['downup'] else 'FAIL'}")

    # Part 2: spectral metrics.
    ref_idx = range(len(ds)) if not args.max_images else idx
    ref = np.array([metrics(ds[i][0].numpy()) for i in ref_idx])
    p99 = np.nanpercentile(ref, 99, axis=0)
    mnames = ["hf", "peak", "chroma"]
    report.append(f"\nPART 2. Spectral artifact metrics. Real val main reference n {len(ref)}, p99: "
                  + ", ".join(f"{m} {v:.4g}" for m, v in zip(mnames, p99)))
    report.append(f"{'group':22} {'n':>5} " + " ".join(f"{m + ' med / p95':>20}" for m in mnames)
                  + "  " + " ".join(f"{'>p99 ' + m:>11}" for m in mnames))

    def line(label, arr):
        if not len(arr):
            return f"{label:22}     0"
        stats = " ".join(f"{np.nanmedian(arr[:, j]):9.4g} / {np.nanpercentile(arr[:, j], 95):8.4g}" for j in range(3))
        share = " ".join(f"{(arr[:, j][~np.isnan(arr[:, j])] > p99[j]).mean():11.3f}" for j in range(3))
        return f"{label:22} {len(arr):>5} {stats}  {share}"

    report.append(line("real val main", ref))
    report.append(line("real sample inputs", real_metrics))
    for name, _ in MODELS:
        arr = np.array([m[1:] for m in gen_metrics[name]])
        report.append(line(f"{name} frames <= {TRAIN_MAX}", arr))
        races = np.array([m[0] for m in gen_metrics[name]])
        for k, rc in enumerate(RACES):
            report.append(line(f"  {rc}", arr[races == k]))

    text = "\n".join(report) + "\n"
    (out / "report.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
