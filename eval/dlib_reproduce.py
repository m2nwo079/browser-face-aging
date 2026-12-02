"""dlib reference reproduction of the UTKFace aligned chips (docs/model-plan.md 6-3-0).

Offline verification only; dlib and its 68-point model are never shipped.

Modes:
  --recovery   6-3-0-1: apply known similarity transforms to official chips and
               check that registration recovers them. Must pass before --measure.
  --measure    6-3-0: reproduce chips from in-the-wild originals with dlib, register
               each to the official chip, judge the residual, and record S_ref (SSIM).
               Search on seed 0, confirm on seed 4. Criteria are fixed in the doc.

Usage:
  .venv/bin/python eval/dlib_reproduce.py --recovery
  .venv/bin/python eval/dlib_reproduce.py --measure
"""

import argparse
import csv
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SPLIT_CSV = ROOT / "ml/outputs/split/utkface_split.csv"
CHIP_DIR = ROOT / "data/utkface-cropped/UTKFace"
WILD_DIRS = [ROOT / f"data/utkface/part{i}" for i in (1, 2, 3)]
SP68 = ROOT / "ml/models/shape_predictor_68_face_landmarks.dat"
SP5 = ROOT / "ml/models/shape_predictor_5_face_landmarks.dat"
OUT_DIR = ROOT / "eval/results/alignment"
RACES = ["White", "Black", "Asian", "Indian", "Others"]

SIZE = 200
CENTER = (SIZE / 2, SIZE / 2)
# Registration ignores the border, where content outside the original image may be filled.
MASK = np.zeros((SIZE, SIZE), np.uint8)
MASK[30:170, 30:170] = 1

# 6-3-0 judgement (median residuals).
LIMIT_T, LIMIT_R, LIMIT_S = 0.5, 0.2, 0.5
# 6-3-0-1 recovery check: one fifth of the 6-3-0 limits; p95 twice that.
REC_T, REC_R, REC_S = 0.1, 0.04, 0.1
# Multi-face separation: d2 >= 10 px and d2 >= 5 * d1.
SEP_ABS, SEP_RATIO, EYE_DIST = 10.0, 5.0, 75.0
DETECT_UPSAMPLE = 1

KNOWN = [
    (0.3, 0, 0, 0), (0, -0.5, 0, 0), (1.5, 1.0, 0, 0),
    (0, 0, 0.1, 0), (0, 0, -0.3, 0), (0, 0, 1.0, 0),
    (0, 0, 0, 0.3), (0, 0, 0, -1.0),
    (0.4, -0.3, 0.15, 0.4),
]

# Search order if the documented recipe fails (6-3-0): (landmarks, size, padding).
COMBOS = [(68, 200, 0.2), (68, 200, 0.25), (5, 200, 0.2), (5, 200, 0.25), (68, 150, 0.2)]


def gray(img_rgb):
    return cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255


def similarity(tx, ty, rot_deg, scale_pct):
    """2x3 matrix: rotate/scale about the chip center, then translate (dst = M @ src)."""
    m = cv2.getRotationMatrix2D(CENTER, rot_deg, 1 + scale_pct / 100)
    m[:, 2] += (tx, ty)
    return m


def decompose(w):
    """Similarity part of a 2x3 warp: center displacement (px), rotation (deg), scale (%)."""
    c = np.array([*CENTER, 1.0])
    dx, dy = w @ c - c[:2]
    rot = math.degrees(math.atan2(-w[1, 0], w[0, 0]))
    scale = math.sqrt(abs(np.linalg.det(w[:, :2])))
    return float(dx), float(dy), rot, (scale - 1) * 100


def _fm_init(ref, mov):
    """Fourier-Mellin + phase correlation initial similarity (mov coords from ref coords)."""
    win = cv2.createHanningWindow((SIZE, SIZE), cv2.CV_32F)

    def logpolar_mag(g):
        f = np.fft.fftshift(np.abs(np.fft.fft2(g * win))).astype(np.float32)
        f = np.log1p(f)
        return cv2.warpPolar(f, (SIZE, SIZE), CENTER, SIZE / 2, cv2.WARP_POLAR_LOG + cv2.INTER_LINEAR)

    (sx, sy), _ = cv2.phaseCorrelate(logpolar_mag(ref), logpolar_mag(mov))
    rot = -sy * 360 / SIZE
    scale = math.exp(sx * math.log(SIZE / 2) / SIZE)
    w = cv2.getRotationMatrix2D(CENTER, rot, scale)
    unrot = cv2.warpAffine(mov, w, (SIZE, SIZE), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP)
    (tx, ty), _ = cv2.phaseCorrelate(ref, unrot)
    w[:, 2] += (tx, ty)
    return w.astype(np.float32)


def register(ref, mov):
    """Affine W with mov(W @ x) ~= ref(x), refined by ECC. Returns (W, ecc_cc) or (None, -1)."""
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 500, 1e-7)
    best = (None, -1.0)
    for init in (np.eye(2, 3, dtype=np.float32), _fm_init(ref, mov)):
        try:
            cc, w = cv2.findTransformECC(ref, mov, init.copy(), cv2.MOTION_AFFINE, crit, MASK, 1)
        except cv2.error:
            continue
        if cc > best[1]:
            best = (w, cc)
    return best


def ssim128(a_rgb, b_rgb):
    """Grayscale SSIM at 128 px (the model input size), before registration."""
    a = cv2.resize(gray(a_rgb), (128, 128), interpolation=cv2.INTER_AREA).astype(np.float64)
    b = cv2.resize(gray(b_rgb), (128, 128), interpolation=cv2.INTER_AREA).astype(np.float64)
    c1, c2 = 0.01**2, 0.03**2
    blur = lambda x: cv2.GaussianBlur(x, (11, 11), 1.5)
    ma, mb = blur(a), blur(b)
    va, vb, cov = blur(a * a) - ma**2, blur(b * b) - mb**2, blur(a * b) - ma * mb
    s = ((2 * ma * mb + c1) * (2 * cov + c2)) / ((ma**2 + mb**2 + c1) * (va + vb + c2))
    return float(s.mean())


def load_rgb(path):
    return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)


def val_rows():
    with open(SPLIT_CSV) as f:
        return [r for r in csv.DictReader(f) if r["subset"] == "val"]


def sample(rows, per_cell, seed, exclude=()):
    """Up to per_cell rows per decade x race cell, seeded, skipping excluded files."""
    cells = defaultdict(list)
    for r in rows:
        if r["file"] not in exclude:
            cells[(int(r["age"]) // 10 * 10, int(r["race"]))].append(r)
    rng = random.Random(seed)
    out = []
    for key in sorted(cells):
        out += rng.sample(cells[key], min(per_cell, len(cells[key])))
    return out


def summarize(errs):
    a = np.abs(np.array(errs))
    return np.median(a, axis=0), np.percentile(a, 95, axis=0)


def recovery():
    rows = val_rows()
    taken = {r["file"] for s in (0, 4) for r in sample(rows, 20, s)}
    picks = sample(rows, 2, 5, exclude=taken)
    errs = []
    for r in picks:
        ref = gray(load_rgb(CHIP_DIR / r["file"]))
        for t in KNOWN:
            mov = cv2.warpAffine(ref, similarity(*t), (SIZE, SIZE), flags=cv2.INTER_LINEAR)
            w, _ = register(ref, mov)
            if w is None:
                errs.append((np.inf, np.inf, np.inf))
                continue
            dx, dy, rot, sc = decompose(w)
            errs.append((math.hypot(dx - t[0], dy - t[1]), rot - t[2], sc - t[3]))
    med, p95 = summarize(errs)
    ok = (med <= (REC_T, REC_R, REC_S)).all() and (p95 <= (2 * REC_T, 2 * REC_R, 2 * REC_S)).all()
    print(f"recovery check: {len(picks)} images x {len(KNOWN)} transforms = {len(errs)} cases (val, seed 5)")
    print(f"  translation error px   median {med[0]:.4f} (<= {REC_T})   p95 {p95[0]:.4f} (<= {2 * REC_T})")
    print(f"  rotation error deg     median {med[1]:.4f} (<= {REC_R})  p95 {p95[1]:.4f} (<= {2 * REC_R})")
    print(f"  scale error %          median {med[2]:.4f} (<= {REC_S})   p95 {p95[2]:.4f} (<= {2 * REC_S})")
    print(f"RESULT: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def wild_path(chip_name):
    name = chip_name[: -len(".chip.jpg")]
    for d in WILD_DIRS:
        if (d / name).exists():
            return d / name
    return None


class Reproducer:
    def __init__(self):
        import dlib

        self.dlib = dlib
        self.detector = dlib.get_frontal_face_detector()
        self.sp = {68: dlib.shape_predictor(str(SP68))}
        if SP5.exists():
            self.sp[5] = dlib.shape_predictor(str(SP5))

    def chips(self, img, points, size, padding):
        out = []
        for det in self.detector(img, DETECT_UPSAMPLE):
            shape = self.sp[points](img, det)
            chip = self.dlib.extract_image_chip(img, self.dlib.get_face_chip_details(shape, size, padding))
            if size != SIZE:
                chip = cv2.resize(chip, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)
            out.append(chip)
        return out


def residual_d(dx, dy, rot, sc):
    return math.hypot(dx, dy) + EYE_DIST * abs(math.radians(rot)) + EYE_DIST * abs(math.log(1 + sc / 100))


def run_combo(rep, picks, combo, label):
    points, size, padding = combo
    rows, excluded = [], defaultdict(lambda: defaultdict(int))
    for r in picks:
        key = (int(r["age"]) // 10 * 10, RACES[int(r["race"])])
        src = wild_path(r["file"])
        if src is None:
            excluded["no original"][key] += 1
            continue
        official = load_rgb(CHIP_DIR / r["file"])
        ref = gray(official)
        cands = []
        for chip in rep.chips(load_rgb(src), points, size, padding):
            w, cc = register(ref, gray(chip))
            if w is None:
                cands.append((math.inf, None, chip))
                continue
            t = decompose(w)
            cands.append((residual_d(*t), t, chip))
        if not cands:
            excluded["no face detected"][key] += 1
            continue
        cands.sort(key=lambda c: c[0])
        d1 = cands[0][0]
        if len(cands) > 1:
            d2 = cands[1][0]
            if not (d2 >= SEP_ABS and d2 >= SEP_RATIO * d1):
                excluded["multi-face not separated"][key] += 1
                continue
        if cands[0][1] is None:
            excluded["registration failed"][key] += 1
            continue
        dx, dy, rot, sc = cands[0][1]
        rows.append((r["file"], key, len(cands), math.hypot(dx, dy), rot, sc, d1, ssim128(cands[0][2], official)))

    errs = [(t, rot, sc) for _, _, _, t, rot, sc, _, _ in rows]
    med, p95 = summarize(errs) if errs else ((math.nan,) * 3, (math.nan,) * 3)
    ok = bool(errs) and med[0] <= LIMIT_T and med[1] <= LIMIT_R and med[2] <= LIMIT_S
    print(f"\n[{label}] landmarks {points}, size {size}, padding {padding}: {len(rows)} of {len(picks)} judged")
    print(f"  residual translation px  median {med[0]:.3f} (<= {LIMIT_T})  p95 {p95[0]:.3f}")
    print(f"  residual rotation deg    median {med[1]:.3f} (<= {LIMIT_R})  p95 {p95[1]:.3f}")
    print(f"  residual scale %         median {med[2]:.3f} (<= {LIMIT_S})  p95 {p95[2]:.3f}")
    within = sum(t <= LIMIT_T and abs(rot) <= LIMIT_R and abs(sc) <= LIMIT_S for _, _, _, t, rot, sc, _, _ in rows)
    print(f"  pairs within all three limits: {within} of {len(rows)}")
    if rows:
        s = np.array([x[-1] for x in rows])
        print(f"  S_ref SSIM(dlib, official) at 128px: median {np.median(s):.4f}  p5 {np.percentile(s, 5):.4f}")
    for reason, cells in excluded.items():
        print(f"  excluded ({reason}): {sum(cells.values())}  " + ", ".join(f"{d}s {r}: {n}" for (d, r), n in sorted(cells.items())))
    print(f"  JUDGEMENT: {'PASS' if ok else 'FAIL'}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"dlib_{label}_lm{points}_s{size}_p{padding}.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "decade", "race", "faces", "translation_px", "rotation_deg", "scale_pct", "d1", "ssim128"])
        for name, (d, race), n, t, rot, sc, d1, ss in rows:
            w.writerow([name, d, race, n, f"{t:.4f}", f"{rot:.4f}", f"{sc:.4f}", f"{d1:.4f}", f"{ss:.4f}"])
    return ok


def measure():
    rows = val_rows()
    search = sample(rows, 20, 0)
    confirm = sample(rows, 20, 4, exclude={r["file"] for r in search})
    rep = Reproducer()
    chosen = None
    for combo in COMBOS:
        if combo[0] not in rep.sp:
            print(f"\n[search] combo {combo} skipped: {SP5.name} not present")
            continue
        if run_combo(rep, search, combo, "search_seed0"):
            chosen = combo
            break
    if chosen is None:
        print("\nRESULT: no combination passed on the search sample. Both inferences stay unconfirmed.")
        return 1
    ok = run_combo(rep, confirm, chosen, "confirm_seed4")
    print(f"\nRESULT: {'CONFIRMED' if ok else 'NOT CONFIRMED'} on the fresh seed-4 sample for {chosen}.")
    return 0 if ok else 1


def demo():
    w = similarity(1.0, -2.0, 0.5, 1.0)
    dx, dy, rot, sc = decompose(w)
    assert abs(dx - 1) < 1e-6 and abs(dy + 2) < 1e-6 and abs(rot - 0.5) < 1e-6 and abs(sc - 1) < 1e-6
    assert residual_d(0, 0, 0, 0) == 0


if __name__ == "__main__":
    demo()
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--recovery", action="store_true")
    mode.add_argument("--measure", action="store_true")
    args = parser.parse_args()
    sys.exit(recovery() if args.recovery else measure())
