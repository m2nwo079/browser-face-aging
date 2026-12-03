"""Evaluation harness: runs an exported ONNX generator on the fixed split and
reports metrics per decade x race (dataset race labels), never only overall.

Runs on the validation split by default. The test split is for final reporting
only and needs --use-test.

Metrics:
  continuity  timelapse smoothness. Each image is aged across a grid of target
              ages and consecutive frames are compared (mean abs pixel diff).
              step   mean step between consecutive frames
              jump   max step / median step (1 = even). Undefined (nan) when the
                     median step is near zero.
              total  mean abs diff between the first and last frame. Near zero
                     means the model ignores the age input: "static output".
              Continuity alone cannot catch a static model (it scores as
              perfectly smooth), so always read it together with static count.
  age rank    (docs/model-plan.md 4-6-2, 4-6-3) the evaluation age model (MiVOLO) scores
              every frame. Per image:
              rho    Spearman rank correlation between target age and predicted age
                     over the frames (average ranks for ties). Undefined (nan) when all
                     predictions tie; an undefined rho counts as a failure together
                     with the static-output flag. Read rho together with total.
              ratio  slope of predicted age on target age, divided by the reference
                     slope (predicted on label age over the val originals of the MiVOLO
                     acceptance run, eval/results/mivolo_acceptance_val.csv). 1 means the
                     frames changed as much as real faces of those ages differ.
              Both use UTKFace labels as the reference (DEX estimates checked by humans).
  age error   per frame: predicted age - target age (MiVOLO). Per image: MAE and signed bias
              over the frames. Reported per input cell (with alignment low-confidence
              marks), per target-age decade (with the evaluator's age low-confidence marks
              on 70s and 80s targets, 4-6-1), and per race. The evaluator reads old faces
              younger (4-6-1), so a negative bias at old targets is partly the evaluator.
              The target-decade table also lists the evaluator's own bias on real val faces
              of that decade (acceptance run) and bias minus that value (reporting only).
  identity    NOT MEASURED yet (needs the evaluation face recognition model).

Evaluation models must differ from the training-loss models (CLAUDE.md).

Model comparisons use COMPARE_FRAMES frames; any other --frames value is marked not comparable.
Cells and races with fewer than MIN_N images print n only, without summaries.

Usage: .venv/bin/python eval/harness.py --model ml/outputs/onnx/cgan.onnx [--limit 5] [--frames 15] [--use-test]
"""

import argparse
import csv
import random
import sys
from collections import defaultdict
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

RACES = ["White", "Black", "Asian", "Indian", "Others"]
OUT_DIR = ROOT / "eval/results"
# One 8-bit pixel level in the [-1, 1] range. Below this, frames look identical.
EPS = 2 / 255
ACCEPTANCE_CSV = OUT_DIR / "mivolo_acceptance_val.csv"
# Fixed frame count for model comparison (4-6-3).
COMPARE_FRAMES = 15
# Minimum images for a cell or race summary (4-6-3).
MIN_N = 10
# Reported share of images with rho at or below this value (4-6-3).
RHO_LOW = 0.5
# Evaluator low-confidence decades (4-6-1) and alignment low-confidence cells (6-6-5).
AGE_LOW_CONF = {70, 80}
ALIGN_LOW_CONF = {(60, "Others"), (70, "Black"), (80, "Asian"), (80, "Black")}


def pick(dataset, limit, seed):
    """Indices of up to `limit` images per decade x race cell, seeded."""
    cells = defaultdict(list)
    for i, row in enumerate(dataset.rows):
        cells[(int(row["age"]) // 10 * 10, int(row["race"]))].append(i)
    rng = random.Random(seed)
    chosen = []
    for key in sorted(cells):
        idx = cells[key]
        chosen += rng.sample(idx, min(limit, len(idx))) if limit else idx
    return chosen


def continuity(frames):
    """frames: [T,3,H,W] in [-1,1]. Returns (mean step, jump ratio or nan, total change)."""
    steps = np.abs(np.diff(frames, axis=0)).mean(axis=(1, 2, 3))
    median = np.median(steps)
    jump = float(steps.max() / median) if median > EPS / len(steps) else float("nan")
    total = float(np.abs(frames[-1] - frames[0]).mean())
    return float(steps.mean()), jump, total


def ranks(x):
    """1-based ranks, ties get the average rank."""
    x = np.asarray(x, dtype=float)
    return np.array([(x < v).sum() + ((x == v).sum() + 1) / 2 for v in x])


def spearman(x, y):
    """Spearman rho, or nan when either side is all ties (undefined)."""
    rx, ry = ranks(x), ranks(y)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def slope(x, y):
    return float(np.polyfit(np.asarray(x, dtype=float), np.asarray(y, dtype=float), 1)[0])


def reference_slope():
    """Predicted age on label age over the val originals of the MiVOLO acceptance run."""
    with open(ACCEPTANCE_CSV) as f:
        rows = list(csv.DictReader(f))
    return slope([r["age"] for r in rows], [r["pred"] for r in rows]), len(rows)


def evaluator_bias_by_decade():
    """Mean (predicted - label) of the evaluator on real val faces, per label decade (4-6-1)."""
    with open(ACCEPTANCE_CSV) as f:
        rows = list(csv.DictReader(f))
    by = defaultdict(list)
    for r in rows:
        by[int(r["age"]) // 10 * 10].append(float(r["pred"]) - float(r["age"]))
    return {d: (float(np.mean(v)), len(v)) for d, v in by.items()}


def flags(decade, race):
    out = []
    if decade in AGE_LOW_CONF:
        out.append("age low confidence")
    if (decade, race) in ALIGN_LOW_CONF:
        out.append("alignment low confidence")
    return f"  [{', '.join(out)}]" if out else ""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--limit", type=int, default=0, help="max images per decade x race cell, 0 = all")
    parser.add_argument("--frames", type=int, default=COMPARE_FRAMES, help="timelapse frames from 20 to 89")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--use-test", action="store_true", help="final reporting only")
    args = parser.parse_args()

    subset = "test" if args.use_test else "val"
    if args.use_test:
        print("WARNING: running on the TEST split. Use it for final reporting only, not for decisions.")

    sess = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])
    ds = UTKFace(subset)
    ages = np.linspace(age_mod.AGE_MIN, age_mod.AGE_MAX, args.frames)
    targets = [np.array([age_mod.normalize(float(a))], dtype=np.float32) for a in ages]
    ref_slope, ref_n = reference_slope()
    age_model = MivoloAge(device="mps" if torch.backends.mps.is_available() else "cpu")

    rows, frame_rows = [], []
    for i in pick(ds, args.limit, args.seed):
        x, _, race = ds[i]
        image = x.unsqueeze(0).numpy()
        frames = np.concatenate([sess.run(["output"], {"image": image, "age": t})[0] for t in targets])
        step, jump, total = continuity(frames)
        static = total < EPS
        pred = age_model.predict(torch.from_numpy(frames)).numpy()
        rho = spearman(ages, pred)
        ratio = slope(ages, pred) / ref_slope
        failure = static or np.isnan(rho)
        err = pred - ages
        decade = int(ds.rows[i]["age"]) // 10 * 10
        rows.append((ds.rows[i]["file"], decade, race, step, jump, total, static,
                     rho, ratio, failure, float(np.abs(err).mean()), float(err.mean())))
        frame_rows += [(ds.rows[i]["file"], decade, race, float(a), float(p_)) for a, p_ in zip(ages, pred)]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{Path(args.model).stem}_{subset}_per_image.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "decade", "race", "continuity_step", "continuity_jump", "total_change", "static",
                    "age_rho", "age_slope_ratio", "age_rank_failure", "age_mae", "age_bias"])
        w.writerows(rows)
    out_frames = OUT_DIR / f"{Path(args.model).stem}_{subset}_per_frame.csv"
    with open(out_frames, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "decade", "race", "target_age", "pred_age"])
        w.writerows(frame_rows)

    def summary(vals):
        v = np.array([r[3:7] for r in vals], dtype=float)
        jumps = v[:, 1][~np.isnan(v[:, 1])]
        jump = f"{np.median(jumps):8.2f}" if len(jumps) else f"{'nan':>8}"
        return f"{len(v):>5}{v[:, 0].mean():>9.4f}{jump}{v[:, 2].mean():>9.4f}{int(v[:, 3].sum()):>8}"

    groups = defaultdict(list)
    for r in rows:
        groups[(r[1], RACES[r[2]])].append(r)
    print(f"model {args.model}, split {subset}, {len(rows)} images, {args.frames} frames, seed {args.seed}")
    print("identity: NOT MEASURED")
    print(f"{'decade':<7}{'race':<8}{'n':>5}{'step':>9}{'jump':>8}{'total':>9}{'static':>8}")
    # Print every cell, including empty ones, so missing groups stay visible.
    for decade in range(age_mod.AGE_MIN // 10 * 10, age_mod.AGE_MAX + 1, 10):
        for race in RACES:
            vals = groups.get((decade, race))
            if vals:
                print(f"{decade}s{'':<4}{race:<8}{summary(vals)}")
            else:
                print(f"{decade}s{'':<4}{race:<8}{0:>5}  no data in {subset}")
    print(f"{'all':<15}{summary(rows)}")

    def rank_summary(vals):
        if len(vals) < MIN_N:
            return f"{len(vals):>5}  n < {MIN_N}, not summarized"
        rho = np.array([r[7] for r in vals])
        ratio = np.array([r[8] for r in vals])
        fail = sum(r[9] for r in vals)
        ok = rho[~np.isnan(rho)]
        med = f"{np.median(ok):>8.3f}" if len(ok) else f"{'nan':>8}"
        low = f"{(ok <= RHO_LOW).mean():>8.2f}" if len(ok) else f"{'nan':>8}"
        return f"{len(vals):>5}{med}{low}{int(np.isnan(rho).sum()):>7}{fail:>6}{np.median(ratio):>8.3f}"

    comparable = "comparable across models" if args.frames == COMPARE_FRAMES else f"NOT comparable (use {COMPARE_FRAMES})"
    print(f"\nage rank (MiVOLO, UTKFace label reference): {args.frames} frames, {comparable}")
    print(f"reference slope {ref_slope:.4f} (predicted on label age, {ref_n} val originals, {ACCEPTANCE_CSV.name})")
    print(f"rho_low = share of defined rho <= {RHO_LOW}; undef = all predictions tied; fail = static or undef")
    header = f"{'n':>5}{'rho_med':>8}{'rho_low':>8}{'undef':>7}{'fail':>6}{'ratio':>8}"
    print(f"{'decade':<7}{'race':<8}{header}")
    for decade in range(age_mod.AGE_MIN // 10 * 10, age_mod.AGE_MAX + 1, 10):
        for race in RACES:
            vals = groups.get((decade, race), [])
            print(f"{decade}s{'':<4}{race:<8}{rank_summary(vals)}{flags(decade, race)}")
    print(f"\n{'race':<15}{header}")
    for race in RACES:
        vals = [r for r in rows if RACES[r[2]] == race]
        note = "  (main audience, always reported separately)" if race == "Asian" else ""
        print(f"{race:<15}{rank_summary(vals)}{note}")
    print(f"{'all':<15}{rank_summary(rows)}")

    def error_summary(maes, biases):
        if len(maes) < MIN_N:
            return f"{len(maes):>5}  n < {MIN_N}, not summarized"
        return f"{len(maes):>5}{np.mean(maes):>8.2f}{np.mean(biases):>+8.2f}"

    print("\nage error (MiVOLO predicted - target, years; UTKFace label agreement, not true age accuracy)")
    print("per input cell (n images; MAE and bias averaged over images, each over all frames)")
    eheader = f"{'n':>5}{'MAE':>8}{'bias':>8}"
    print(f"{'decade':<7}{'race':<8}{eheader}")
    for decade in range(age_mod.AGE_MIN // 10 * 10, age_mod.AGE_MAX + 1, 10):
        for race in RACES:
            vals = groups.get((decade, race), [])
            print(f"{decade}s{'':<4}{race:<8}{error_summary([r[10] for r in vals], [r[11] for r in vals])}"
                  f"{flags(decade, race)}")
    print("\nper target-age decade (n images; frames whose target falls in the decade)")
    print("eval_bias = evaluator bias on real val faces of that decade (acceptance run, n faces); "
          "bias - eval_bias is reporting only")
    eval_bias = evaluator_bias_by_decade()
    print(f"{'target':<15}{eheader}{'eval_bias':>11}{'(n)':>6}{'bias-eval':>11}")
    for decade in range(age_mod.AGE_MIN // 10 * 10, age_mod.AGE_MAX + 1, 10):
        by_image = defaultdict(list)
        for f_, _, _, a, p_ in frame_rows:
            if decade <= a < decade + 10:
                by_image[f_].append(p_ - a)
        errs = list(by_image.values())
        mark = "  [age low confidence]" if decade in AGE_LOW_CONF else ""
        eb, en = eval_bias.get(decade, (float("nan"), 0))
        extra = ""
        if len(errs) >= MIN_N:
            extra = f"{eb:>+11.2f}{en:>6}{np.mean([np.mean(e) for e in errs]) - eb:>+11.2f}"
        print(f"{decade}s{'':<12}{error_summary([np.abs(e).mean() for e in errs], [np.mean(e) for e in errs])}{extra}{mark}")
    print(f"\n{'race':<15}{eheader}")
    for race in RACES:
        vals = [r for r in rows if RACES[r[2]] == race]
        note = "  (main audience, always reported separately)" if race == "Asian" else ""
        print(f"{race:<15}{error_summary([r[10] for r in vals], [r[11] for r in vals])}{note}")
    print(f"{'all':<15}{error_summary([r[10] for r in rows], [r[11] for r in rows])}")
    print(f"wrote {out}")
    print(f"wrote {out_frames}")


if __name__ == "__main__":
    even = np.stack([np.full((3, 2, 2), k * 0.1) for k in range(5)])
    assert abs(continuity(even)[1] - 1) < 1e-6, "even steps -> jump ratio 1"
    jumpy = even.copy()
    jumpy[4] += 1
    assert continuity(jumpy)[1] > 5, "a big last step must show as a jump"
    still = np.zeros((5, 3, 2, 2))
    _, jump, total = continuity(still)
    assert np.isnan(jump) and total < EPS, "static output: jump undefined, total ~0"
    assert ranks([3, 1, 3, 2]).tolist() == [3.5, 1, 3.5, 2], "ties get the average rank"
    assert abs(spearman([1, 2, 3, 4], [10, 20, 30, 40]) - 1) < 1e-12
    assert abs(spearman([1, 2, 3, 4], [4, 3, 2, 1]) + 1) < 1e-12
    assert np.isnan(spearman([1, 2, 3, 4], [5, 5, 5, 5])), "all predictions tied -> undefined"
    assert abs(slope([20, 40, 60], [30, 40, 50]) - 0.5) < 1e-12
    main()
