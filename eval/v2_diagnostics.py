"""v2 diagnostics after the planning owner's visual check (docs/model-plan.md 10-29). Report only; no verdict change.

Sample: the 10-13 sample (val main set, harness pick(), seed 0, 287 images, frames 20-69 of 15). Test is never used.
Settings fixed before measuring.

Part 1, spectral metrics with the band extended to lower frequencies (Y channel, mean removed, Hann window):
  peak      max power / ring median, 0.10 <= r <= 0.50   (the G6 metric, for reference)
  peak_low  same, 0.03 <= r < 0.10
  peak_ext  same, 0.03 <= r <= 0.50
  diag      power within 10 degrees of the two diagonal orientations / power, 0.03 <= r <= 0.25
            (isotropic texture gives 40/180 = 0.222)
Groups: real val main faces (reference), v1 16k, w3 28k, w10 28k, v2 4k-30k, every frame with target <= 69.
Reported per group: median, p95, share above the real p99, and AUC (P(generated frame > real face)).
No threshold is set here.

Part 3, upper-lip masking: for each aging frame (target >= source age, target <= 69), the region is
replaced with the input image's pixels and MiVOLO re-reads the age. Regions on the 128px aligned face,
from the alignment template's mean MediaPipe landmarks (eval/parity/align_template.json):
  lip       x 38-88, y 74-89  (subnasale y 73.9 to inner upper lip y 89.0, mouth corners x 41.2 / 85.4, +/-3 px)
  forehead  x 38-88, y 3-18   (same size, control)
  chin      x 38-88, y 102-117 (same size, control)
Reported per target decade 30s-60s and per input gender (UTKFace label): median paired change
(masked - unmasked MiVOLO, years) with a bootstrap 95% interval (images resampled, 10,000 draws, seed 0).
Models: v2 30k (asked) and v1 16k (comparison).

Part 2 (gender flips) is not here: the MiVOLO checkpoint in use is age-only (eval/age_eval.py).

Usage: .venv/bin/python eval/v2_diagnostics.py [--max-images N --out DIR]   (N > 0: quick check)
"""

import argparse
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
from artifact_check import HANN, R, RING  # noqa: E402
from data import UTKFace  # noqa: E402
from harness import pick, read_list  # noqa: E402

RESULTS = ROOT / "eval/results"
ONNX = ROOT / "ml/outputs/onnx"
MODELS = [("v1 16k", "hrfae_kaggle_s016000"), ("w3 28k", "hrfae_age3_kaggle_s028000"),
          ("w10 28k", "hrfae_age10_kaggle_s028000")] + \
         [(f"v2 {s}k", f"hrfae_v2_kaggle_s{s:03d}000") for s in (4, 8, 12, 16, 20, 24, 28, 30)]
MASK_MODELS = [("v2 30k", "hrfae_v2_kaggle_s030000"), ("v1 16k", "hrfae_kaggle_s016000")]
BANDS = {"peak": (0.10, 0.50), "peak_low": (0.03, 0.10), "peak_ext": (0.03, 0.50)}
DIAG_BAND, DIAG_WIDTH = (0.03, 0.25), 10
REGIONS = {"lip": (slice(74, 90), slice(38, 89)), "forehead": (slice(3, 19), slice(38, 89)),
           "chin": (slice(102, 118), slice(38, 89))}
DECADES = [30, 40, 50, 60]
TRAIN_MAX = 69
DRAWS, SEED = 10000, 0

_fy, _fx = np.meshgrid(np.fft.fftshift(np.fft.fftfreq(128)), np.fft.fftshift(np.fft.fftfreq(128)), indexing="ij")
ANGLE = np.degrees(np.arctan2(_fy, _fx)) % 180
DIAG = (np.abs(ANGLE - 45) <= DIAG_WIDTH) | (np.abs(ANGLE - 135) <= DIAG_WIDTH)
DIAG_IN = (R >= DIAG_BAND[0]) & (R <= DIAG_BAND[1])
BAND_MASKS = {}
for name, (lo, hi) in BANDS.items():
    band = (R >= lo) & ((R < hi) if name == "peak_low" else (R <= hi))
    BAND_MASKS[name] = (band, [(RING == k) for k in np.unique(RING[band])])


def spectral(img):
    """img [3,128,128] in [-1, 1] -> {metric: value}."""
    y = 0.299 * img[0] + 0.587 * img[1] + 0.114 * img[2]
    p = np.abs(np.fft.fftshift(np.fft.fft2((y - y.mean()) * HANN))) ** 2
    out = {}
    for name, (band, rings) in BAND_MASKS.items():
        norm = np.zeros_like(p)
        for ring in rings:
            norm[ring] = p[ring] / np.median(p[ring])
        out[name] = float(norm[band].max())
    out["diag"] = float(p[DIAG_IN & DIAG].sum() / p[DIAG_IN].sum())
    return out


def auc(gen, real):
    """P(generated > real) with ties at 1/2, by ranks."""
    allv = np.concatenate([gen, real])
    ranks = np.argsort(np.argsort(allv)) + 1.0
    return float((ranks[:len(gen)].sum() - len(gen) * (len(gen) + 1) / 2) / (len(gen) * len(real)))


def boot_median(x, rng):
    draws = rng.integers(0, len(x), size=(DRAWS, len(x)))
    return np.percentile(np.median(x[draws], axis=1), [2.5, 97.5])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-images", type=int, default=0)
    parser.add_argument("--out", default=str(RESULTS / "v2_diagnostics"))
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report = []

    ds = UTKFace("val", exclude=read_list(ROOT / "eval/lists/main_exclusions.csv", "val"))
    idx = pick(ds, 10, SEED)
    ref_idx = range(len(ds))
    if args.max_images:
        idx, ref_idx = idx[:args.max_images], idx[:args.max_images]
    ages = np.linspace(age_mod.AGE_MIN, age_mod.AGE_MAX, 15)
    ages = ages[ages <= TRAIN_MAX]
    targets = [np.array([age_mod.normalize(float(a))], dtype=np.float32) for a in ages]
    images = {i: ds[i][0].numpy() for i in idx}

    def frames_of(stem, i):
        sess = sessions.setdefault(stem, ort.InferenceSession(str(ONNX / f"{stem}.onnx"),
                                                              providers=["CPUExecutionProvider"]))
        return np.concatenate([sess.run(["output"], {"image": images[i][None], "age": t})[0] for t in targets])

    sessions = {}
    # Part 1.
    metrics = list(BANDS) + ["diag"]
    real = [spectral(ds[i][0].numpy()) for i in ref_idx]
    real = {m: np.array([r[m] for r in real]) for m in metrics}
    p99 = {m: np.percentile(real[m], 99) for m in metrics}
    report.append(f"PART 1. Spectral metrics, real val main reference n {len(real['peak'])}; "
                  + ", ".join(f"{m} p99 {p99[m]:.4g}" for m in metrics))
    report.append(f"{'group':10} {'n':>5}  " + "  ".join(f"{m + ' med/p95/>p99/AUC':>34}" for m in metrics))

    def line(label, vals):
        cells = []
        for m in metrics:
            v = vals[m]
            cells.append(f"{np.median(v):8.4g}/{np.percentile(v, 95):8.4g}/{(v > p99[m]).mean():5.3f}/"
                         f"{auc(v, real[m]) if label != 'real' else 0.5:5.3f}")
        return f"{label:10} {len(vals['peak']):>5}  " + "  ".join(f"{c:>34}" for c in cells)

    report.append(line("real", real))
    for name, stem in MODELS:
        vals = [spectral(fr) for i in idx for fr in frames_of(stem, i)]
        report.append(line(name, {m: np.array([v[m] for v in vals]) for m in metrics}))
    report.append("(AUC: probability that a generated frame scores above a real face; 0.5 = no separation)")

    # Part 3.
    mivolo = MivoloAge(device="mps" if torch.backends.mps.is_available() else "cpu")
    rng = np.random.default_rng(SEED)
    report.append("\nPART 3. Region masking with the input's pixels, MiVOLO masked - unmasked (years), aging frames "
                  f"<= {TRAIN_MAX}; median paired change [bootstrap 95%] (n frames)")
    for name, stem in MASK_MODELS:
        rows = []
        for i in idx:
            src, gender = int(ds.rows[i]["age"]), int(ds.rows[i]["file"].split("_")[1])
            keep = ages >= src
            if not keep.any():
                continue
            fr = frames_of(stem, i)[keep]
            batches = {"none": fr}
            for reg, (ys, xs) in REGIONS.items():
                masked = fr.copy()
                masked[:, :, ys, xs] = images[i][None, :, ys, xs]
                batches[reg] = masked
            reads = {k: mivolo.predict(torch.from_numpy(v)).numpy() for k, v in batches.items()}
            for k, a in enumerate(ages[keep]):
                rows.append((a, gender, reads["none"][k], *(reads[r][k] - reads["none"][k] for r in REGIONS)))
        rows = np.array(rows)
        for g, gname in ((1, "female"), (0, "male")):
            for d in DECADES:
                sel = rows[(rows[:, 1] == g) & ((rows[:, 0] // 10 * 10) == d)]
                if len(sel) < 10:
                    report.append(f"{name:7} {gname:6} {d}s  n {len(sel)} < 10, not summarized")
                    continue
                cells = []
                for j, reg in enumerate(REGIONS):
                    x = sel[:, 3 + j]
                    lo, hi = boot_median(x, rng)
                    cells.append(f"{reg} {np.median(x):+5.2f} [{lo:+5.2f}, {hi:+5.2f}]")
                report.append(f"{name:7} {gname:6} {d}s  unmasked median {np.median(sel[:, 2]):5.1f}  "
                              + "  ".join(cells) + f"  (n {len(sel)})")

    text = "\n".join(report) + "\n"
    (out / "report.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
