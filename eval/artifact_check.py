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
import random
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
from hrfae_train import REGRESSOR, REGRESSOR_9_6, REGRESSOR_9_6_SHA256, load_regressor, sha256  # noqa: E402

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


# ---- v2 gate G6 and reported metrics (docs/model-plan.md 10-24, 10-26), used by eval/select_checkpoint.py ----
# G6 threshold: p99 of peak over the real val main faces (10-23-2), fixed by the 10-24 decision.
G6_PEAK = 224.6
G6_MAX_SHARE = 0.05
G6_MIN_N = 10
# Real val main p99 of hf and chroma (10-23-2), report only.
HF_P99, CHROMA_P99 = 0.02417, 0.02902
PROBE_TARGET = 65
PROBE_FAKES = ONNX / "hrfae_kaggle_s016000.onnx"


def val_main():
    return UTKFace("val", exclude=read_list(ROOT / "eval/lists/main_exclusions.csv", "val"))


def candidate_metrics(onnx_path, files, frame_csv, dev):
    """G6 (gate) and the exploitation monitor (report) for one candidate over the images in `files`.

    Frames: the harness's 15 targets limited to <= 69. G6 uses every such frame; the monitor uses
    the G5 frame set (target >= source age) and MiVOLO readings from the harness per-frame CSV.
    """
    ds = val_main()
    by_file = {r["file"]: i for i, r in enumerate(ds.rows)}
    ages = np.linspace(age_mod.AGE_MIN, age_mod.AGE_MAX, FRAMES)
    ages = ages[ages <= TRAIN_MAX]
    targets = [np.array([age_mod.normalize(float(a))], dtype=np.float32) for a in ages]
    with open(frame_csv) as f:
        miv = {(r["file"], round(float(r["target_age"]), 3)): float(r["pred_age"]) for r in csv.DictReader(f)}
    regs = {"train": load_regressor(REGRESSOR, dev), "9-6": load_regressor(REGRESSOR_9_6, dev, REGRESSOR_9_6_SHA256)}
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    mets, mon = [], []
    for file in files:
        i = by_file[file]
        x, _, race = ds[i]
        src = int(ds.rows[i]["age"])
        frames = np.concatenate([sess.run(["output"], {"image": x.unsqueeze(0).numpy(), "age": t})[0]
                                 for t in targets])
        mets += [(race,) + metrics(fr) for fr in frames]
        keep = ages >= src
        if keep.any():
            batch = torch.from_numpy(frames[keep])
            with torch.no_grad():
                reads = {"train plain": regs["train"](batch.to(dev)), "train blur": regs["train"](blur(batch).to(dev)),
                         "train downup": regs["train"](downup(batch).to(dev)), "9-6 plain": regs["9-6"](batch.to(dev))}
            reads = {k: v.cpu().numpy() for k, v in reads.items()}
            for k, a in enumerate(ages[keep]):
                mon.append((float(a), miv[(file, round(float(a), 3))], *(float(reads[n][k]) for n in reads)))
    arr = np.array([m[1:] for m in mets])
    races = np.array([m[0] for m in mets])
    over = arr[:, 1] > G6_PEAK
    share = {"all": (float(over.mean()), len(over))}
    for k, rc in enumerate(RACES):
        sel = races == k
        share[rc] = (float(over[sel].mean()) if sel.any() else float("nan"), int(sel.sum()))
    ok = all(v[0] <= G6_MAX_SHARE for name, v in share.items() if v[1] >= G6_MIN_N)
    with np.errstate(invalid="ignore"):
        report = {"peak median": float(np.median(arr[:, 1])),
                  "hf share": float((arr[:, 0] > HF_P99).mean()),
                  "chroma share": float(np.nanmean(np.where(np.isnan(arr[:, 2]), np.nan, arr[:, 2] > CHROMA_P99)))}
    names = ["train plain", "train blur", "train downup", "9-6 plain"]
    monitor = {}
    for d in DECADES:
        ts = sorted({m[0] for m in mon if int(m[0]) // 10 * 10 == d})
        if ts:
            med = np.mean([np.median([m[1:] for m in mon if m[0] == t], axis=0) for t in ts], axis=0)
            monitor[d] = {n: float(med[1 + j] - med[0]) for j, n in enumerate(names)}
    return {"g6_share": share, "g6_pass": ok, "report": report, "monitor": monitor}


def fmt_candidate_metrics(res):
    lines = [f"  G6 artifact: share of frames (target <= {TRAIN_MAX}) with peak > {G6_PEAK}, <= {G6_MAX_SHARE} "
             f"overall and per race (judged when n >= {G6_MIN_N})"]
    for name, (v, n) in res["g6_share"].items():
        verdict = "not judged" if n < G6_MIN_N else ("PASS" if v <= G6_MAX_SHARE else "FAIL")
        lines.append(f"     {name:7} {v:.3f} (n {n})  {verdict}")
    r = res["report"]
    lines.append(f"  G6: {'PASS' if res['g6_pass'] else 'FAIL'}; report only: peak median {r['peak median']:.1f}, "
                 f"hf share > real p99 {r['hf share']:.3f}, chroma share > real p99 {r['chroma share']:.3f}")
    lines.append("  exploitation monitor (report only): regressor - MiVOLO on aging frames, per decade")
    for d, v in res["monitor"].items():
        lines.append(f"     {d}s " + ", ".join(f"{n} {g:+.1f}" for n, g in v.items()))
    return "\n".join(lines)


_probe_cache = {}


def d_probe(ckpt_path, dev):
    """Report only: AUC of the checkpoint's discriminator (eval mode) separating the 287 real sample faces
    from v1 16k outputs at target 65 (hatching confirmed, 10-22). 1.0: every real face scores above every fake.
    A two-scale discriminator (v3) gives one AUC per scale, 128 px first."""
    from hrfae import Discriminator, MultiScaleDiscriminator
    if not _probe_cache:
        ds = val_main()
        idx = pick(ds, LIMIT, SEED)
        real = torch.stack([ds[i][0] for i in idx])
        sess = ort.InferenceSession(str(PROBE_FAKES), providers=["CPUExecutionProvider"])
        age = np.array([age_mod.normalize(PROBE_TARGET)], dtype=np.float32)
        fake = torch.from_numpy(np.concatenate([sess.run(["output"], {"image": x[None].numpy(), "age": age})[0]
                                                for x in real]))
        _probe_cache.update(real=real, fake=fake)
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    args = state.get("args", {})
    scales = args.get("d_scales", 1)
    D = MultiScaleDiscriminator(scales, bn=False) if scales > 1 else Discriminator(bn=not args.get("d_no_bn", False))
    D.load_state_dict(state["D"])
    D = D.eval().to(dev)
    with torch.no_grad():
        outs_r, outs_f = D(_probe_cache["real"].to(dev)), D(_probe_cache["fake"].to(dev))
    if scales == 1:
        outs_r, outs_f = [outs_r], [outs_f]
    aucs = []
    for o_r, o_f in zip(outs_r, outs_f):
        sr, sf = o_r.mean(dim=(1, 2, 3)).cpu().numpy(), o_f.mean(dim=(1, 2, 3)).cpu().numpy()
        aucs.append(float((sr[:, None] > sf[None, :]).mean() + 0.5 * (sr[:, None] == sf[None, :]).mean()))
    return aucs[0] if scales == 1 else aucs


def fmt_probe(value):
    return f"{value:.3f}" if isinstance(value, float) else ", ".join(f"{s}px {v:.3f}" for s, v in zip((128, 64), value))


VISUAL_TARGETS = (45, 65)


def visual_inputs(ds):
    """The fixed 10 visual-check inputs (10-22, 10-31-3): from the 287 sample, ages 20-39, two per race, seed 0."""
    idx = pick(ds, LIMIT, SEED)
    rng, chosen = random.Random(SEED), []
    for race in range(len(RACES)):
        pool = sorted((i for i in idx if 20 <= int(ds.rows[i]["age"]) <= 39 and int(ds.rows[i]["race"]) == race),
                      key=lambda i: ds.rows[i]["file"])
        chosen += rng.sample(pool, 2)
    return chosen


def visual_sheet(onnx_path, path):
    """One PNG per candidate: 10 rows (fixed inputs), columns input, target 45, target 65; no text."""
    ds = val_main()
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    rows = []
    for i in visual_inputs(ds):
        x = ds[i][0].numpy()[None]
        outs = [sess.run(["output"], {"image": x, "age": np.array([age_mod.normalize(t)], dtype=np.float32)})[0][0]
                for t in VISUAL_TARGETS]
        rows.append(np.concatenate([x[0]] + outs, axis=2))
    img = np.concatenate(rows, axis=1)
    Image.fromarray(((np.clip(img, -1, 1) + 1) * 127.5).round().astype(np.uint8).transpose(1, 2, 0)).save(path)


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
        reg = load_regressor(REGRESSOR_9_6, dev, REGRESSOR_9_6_SHA256)
        reg_note = f"regressor {REGRESSOR_9_6} sha256 {sha256(REGRESSOR_9_6)} (9-6)"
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
