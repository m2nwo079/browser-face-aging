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
  identity    (docs/model-plan.md 4-7) ArcFace buffalo_l through eval/arcface.py (onnxruntime,
              parity-checked against insightface 2.1). Per frame: cosine similarity between
              the input face and the generated face. Faces the detector cannot find are
              counted as detection failures, never dropped: raw failure counts are printed
              for every cell, even below MIN_N. Per image: mean and min similarity over the
              detected frames. Compare identity scores between models only within the same
              race (buffalo_l reports much lower accuracy on East Asian faces).

Evaluation models must differ from the training-loss models (CLAUDE.md).

Evaluation sets (docs/model-plan.md 7-10): the main set (the split minus confirmed duplicates of
train images, eval/lists/main_exclusions.csv) is evaluated by default; every table is also printed
for the strict diagnostic subset (eval/lists/strict_exclusions.csv), followed by a main vs strict
summary per race. The difference measures the effect of remaining train leakage.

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
from arcface import ArcFace, cosine, to_bgr_uint8  # noqa: E402
from data import UTKFace  # noqa: E402

RACES = ["White", "Black", "Asian", "Indian", "Others"]
OUT_DIR = ROOT / "eval/results"
# One 8-bit pixel level in the [-1, 1] range. Below this, frames look identical.
EPS = 2 / 255
ACCEPTANCE_CSV = OUT_DIR / "mivolo_acceptance_val.csv"
# Exclusion lists built by eval/build_lists.py (docs/model-plan.md 7-10, 7-11).
LISTS = ROOT / "eval/lists"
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


def read_list(path, subset):
    with open(path) as f:
        return {r["file"] for r in csv.DictReader(f) if r["split"] == subset}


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
    parser.add_argument("--exclude-sample", default=None,
                        help="CSV with a 'file' column: images left out before sampling, for a sample disjoint "
                             "from an earlier one (docs/model-plan.md 10-15)")
    parser.add_argument("--use-test", action="store_true", help="final reporting only")
    args = parser.parse_args()

    subset = "test" if args.use_test else "val"
    if args.use_test:
        print("WARNING: running on the TEST split. Use it for final reporting only, not for decisions.")

    sess = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])
    main_ex = read_list(LISTS / "main_exclusions.csv", subset)
    strict_ex = read_list(LISTS / "strict_exclusions.csv", subset)
    prior = set()
    if args.exclude_sample:
        with open(args.exclude_sample) as f:
            prior = {r["file"] for r in csv.DictReader(f)}
        print(f"excluding {len(prior)} images of an earlier sample ({args.exclude_sample}) before sampling, seed {args.seed}")
    ds = UTKFace(subset, exclude=main_ex | prior)
    ages = np.linspace(age_mod.AGE_MIN, age_mod.AGE_MAX, args.frames)
    targets = [np.array([age_mod.normalize(float(a))], dtype=np.float32) for a in ages]
    ref_slope, ref_n = reference_slope()
    age_model = MivoloAge(device="mps" if torch.backends.mps.is_available() else "cpu")
    face_model = ArcFace()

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
        ref_emb, _, _ = face_model.embed(to_bgr_uint8(x.numpy()))
        sims, detected = [], []
        for frame in frames:
            emb, _, _ = face_model.embed(to_bgr_uint8(frame))
            detected.append(emb is not None)
            sims.append(cosine(ref_emb, emb) if emb is not None and ref_emb is not None else float("nan"))
        sims = np.array(sims)
        ok = sims[~np.isnan(sims)]
        rows.append((ds.rows[i]["file"], decade, race, step, jump, total, static,
                     rho, ratio, failure, float(np.abs(err).mean()), float(err.mean()),
                     ref_emb is not None, float(ok.mean()) if len(ok) else float("nan"),
                     float(ok.min()) if len(ok) else float("nan"), int(len(frames) - sum(detected)), len(frames)))
        frame_rows += [(ds.rows[i]["file"], decade, race, float(a), float(p_), bool(d_), float(s_))
                       for a, p_, d_, s_ in zip(ages, pred, detected, sims)]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{Path(args.model).stem}_{subset}_per_image.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "decade", "race", "continuity_step", "continuity_jump", "total_change", "static",
                    "age_rho", "age_slope_ratio", "age_rank_failure", "age_mae", "age_bias",
                    "id_input_detected", "id_sim_mean", "id_sim_min", "id_frames_undetected", "frames",
                    "in_strict_subset"])
        w.writerows([r + (r[0] not in strict_ex,) for r in rows])
    out_frames = OUT_DIR / f"{Path(args.model).stem}_{subset}_per_frame.csv"
    with open(out_frames, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "decade", "race", "target_age", "pred_age", "id_face_detected", "id_sim"])
        w.writerows(frame_rows)

    def report(rows, frame_rows, title):
        def summary(vals):
            v = np.array([r[3:7] for r in vals], dtype=float)
            jumps = v[:, 1][~np.isnan(v[:, 1])]
            jump = f"{np.median(jumps):8.2f}" if len(jumps) else f"{'nan':>8}"
            return f"{len(v):>5}{v[:, 0].mean():>9.4f}{jump}{v[:, 2].mean():>9.4f}{int(v[:, 3].sum()):>8}"

        groups = defaultdict(list)
        for r in rows:
            groups[(r[1], RACES[r[2]])].append(r)
        print(f"\n===== {title} =====")
        print(f"model {args.model}, split {subset}, {len(rows)} images, {args.frames} frames, seed {args.seed}")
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
            for f_, _, _, a, p_, *_ in frame_rows:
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

        def id_summary(vals):
            frames_total = sum(r[16] for r in vals)
            fails = sum(r[15] for r in vals)
            imgs_fail = sum(r[15] > 0 for r in vals)
            in_undet = sum(not r[12] for r in vals)
            counts = f"{len(vals):>5}{in_undet:>7}{fails:>6}/{frames_total:<6}{imgs_fail:>6}"
            if len(vals) < MIN_N:
                return f"{counts}  n < {MIN_N}, similarity not summarized"
            mean_s = np.array([r[13] for r in vals])
            min_s = np.array([r[14] for r in vals])
            mean_s, min_s = mean_s[~np.isnan(mean_s)], min_s[~np.isnan(min_s)]
            med = f"{np.median(mean_s):>9.3f}" if len(mean_s) else f"{'nan':>9}"
            mmin = f"{np.median(min_s):>9.3f}" if len(min_s) else f"{'nan':>9}"
            return f"{counts}{med}{mmin}"

        print("\nidentity (ArcFace buffalo_l cosine, input face vs generated frame; compare models only within the same race)")
        print("in_undet = input face not detected; fail = generated frames with no detected face / all frames;")
        print("img_fail = images with at least one undetected frame; sim_med / min_med = median over images of the")
        print("per-image mean / min similarity over detected frames. Counts are printed for every cell.")
        iheader = f"{'n':>5}{'in_undet':>7}{'fail/frames':>13}{'img_fail':>6}{'sim_med':>9}{'min_med':>9}"
        print(f"{'decade':<7}{'race':<8}{iheader}")
        for decade in range(age_mod.AGE_MIN // 10 * 10, age_mod.AGE_MAX + 1, 10):
            for race in RACES:
                vals = groups.get((decade, race), [])
                print(f"{decade}s{'':<4}{race:<8}{id_summary(vals)}{flags(decade, race)}")
        print(f"\n{'race':<15}{iheader}")
        for race in RACES:
            vals = [r for r in rows if RACES[r[2]] == race]
            note = "  (main audience, always reported separately)" if race == "Asian" else ""
            print(f"{race:<15}{id_summary(vals)}{note}")
        print(f"{'all':<15}{id_summary(rows)}  (pooled across races: do not compare races)")

    def key_metrics(vals):
        """n, median rho, median slope ratio, mean age MAE, median identity similarity, undetected frames."""
        if len(vals) < MIN_N:
            return f"{len(vals):>5}  n < {MIN_N}{'':>27}{sum(r[15] for r in vals):>6}"
        rho = np.array([r[7] for r in vals])
        rho = rho[~np.isnan(rho)]
        sim = np.array([r[13] for r in vals])
        sim = sim[~np.isnan(sim)]
        return (f"{len(vals):>5}{(np.median(rho) if len(rho) else float('nan')):>8.3f}"
                f"{np.median([r[8] for r in vals]):>8.3f}{np.mean([r[10] for r in vals]):>8.2f}"
                f"{(np.median(sim) if len(sim) else float('nan')):>8.3f}{sum(r[15] for r in vals):>6}")

    strict_rows = [r for r in rows if r[0] not in strict_ex]
    strict_frames = [f_ for f_ in frame_rows if f_[0] not in strict_ex]
    report(rows, frame_rows, f"MAIN SET: {subset} minus {len(main_ex)} confirmed train duplicates (eval/lists/main_exclusions.csv)")
    report(strict_rows, strict_frames, f"STRICT SUBSET: main set minus {len(strict_ex - main_ex)} more images (eval/lists/strict_exclusions.csv)")
    print("\n===== MAIN vs STRICT, key metrics per race (compare models only within a race) =====")
    kh = f"{'n':>5}{'rho':>8}{'ratio':>8}{'MAE':>8}{'id_sim':>8}{'undet':>6}"
    print(f"{'race':<9}{'main ' + kh:>44}   |{'strict ' + kh:>44}")
    for race in RACES + ["all"]:
        m = [r for r in rows if race == "all" or RACES[r[2]] == race]
        t = [r for r in strict_rows if race == "all" or RACES[r[2]] == race]
        note = "  (main audience)" if race == "Asian" else ""
        print(f"{race:<9}{key_metrics(m):>44}   |{key_metrics(t):>44}{note}")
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
