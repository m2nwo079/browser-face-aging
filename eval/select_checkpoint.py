"""Checkpoint selection, exactly as fixed in docs/model-plan.md 8-4 (plain cGAN) and 10-6 (HRFAE-style).

Val main set only (the harness default); test is never used here.

For every candidate (every 4,000 steps and the final checkpoint):
  1. export to ONNX with ml/export_onnx.py; a candidate that fails the export or the
     WebGPU operator check is not evaluated
  2. run eval/harness.py with 15 frames and --limit 10 (up to 10 images per cell, seed 0)
  3. apply the gates (all must pass):
     G1 age-rank failures (static or undefined rho) <= 5% of images
     G2 undetected generated faces <= 5% of frames, overall and for Asian
     G3 for each race with n >= 10: median per-image mean identity similarity > that race's
        impostor p99 (7-6-2, new baseline, pooled per race)
     G4 median slope ratio >= 0.5, overall and for each race with n >= 10
        --model cgan: 15-frame slope (targets 20-89) / overall reference 0.7945 (8-4)
        --model hrfae: slope over the frames with targets inside 20-69 / the image's own-race
        reference slope over real val faces aged 20-69 (10-15; changed after the 10-13 results,
        see docs). The old G4 value is printed next to it for reference only.
Selection: among passing candidates the highest overall median rho; within 0.01 of the best,
the higher overall median identity similarity. Baseline-only exception (8-4, --model cgan only):
if none passes, the same ranking over all evaluated candidates, labeled "gate-failing baseline".
For --model hrfae there is no exception: if none passes, nothing is selected (report and stop, 10-6).
The HRFAE-style model is exported as FP32 only (10-12).
The selected checkpoint is then evaluated on the full val main set and strict subset.

G5 calibration (10-19, models with calibration on: the two age-weight runs): aging-direction frames only
(target >= source age), each frame target t <= 69 compared with real val main faces labeled t +/- 2 years:
gap(t) = median MiVOLO of generated frames - median MiVOLO of those real faces; a frame needs n >= 10 on
both sides. Per decade 30s-60s the mean of its frame gaps must satisfy |gap| <= 3.0 years. Asian is
reported separately under the same n rule and is not gated; Asian is also reported with a t +/- 5 year
window (report only, 10-20). Candidates of several --model runs are pooled and ranked together.
Ranking with G5 on (10-20): among candidates passing all gates including G5, the smallest maximum
|gap| over the 30s-60s decades; within 0.25 years of the best, the higher overall median identity
similarity. Rho does not rank these candidates. G5 is applied to the limit-10 sample and again to the full val main set of the
selected checkpoint; a full-set G5 failure is reported and the run stops there (no fallback).

G6 artifact gate (10-24, --model hrfae_v2): over every generated frame with target <= 69, the share
with spectral peak > 224.6 (real val main p99, eval/artifact_check.py metrics) must be <= 5% overall and
for each race with n >= 10. Applied to the limit-10 sample and again to the full val main set of the
selected checkpoint (a full-set failure is reported and the run stops). Reported with it, not gated:
hf and chroma shares, the exploitation monitor (training regressor and 9-6 regressor minus MiVOLO on
aging frames, per decade) and the discriminator probe AUC (10-26-2). Ranking as with G5 (10-20).

Visual gate (10-30, 10-32, --model hrfae_v3), two stages:
  stage 1 (no --visual-verdicts): G1-G6 for every candidate as above, then one blinded sheet per evaluated
     candidate (visual/<code>.png: 10 fixed val inputs, columns input, target 45, target 65; codes shuffled
     with seed 0), an empty visual/visual_verdicts.csv for the planning owner, the code key in
     visual_key/visual_key.csv (not to be opened before judging) and stage1_state.json. Stops there.
  stage 2 (--visual-verdicts <filled csv>): reads stage1_state.json and the verdicts, applies the 10-32-1
     rule per code (Q1 artifact "y" <= 1 of 10, Q2 painted "y" = 0, Q3 older "y" >= 7, Q4 same person
     "y" >= 9; u never counts as y), a candidate passes only with G1-G6 and the visual gate, then ranks
     (10-20) and runs the full val stage. Stops on an incomplete or malformed verdict file.

A fresh sample disjoint from an earlier one: --seed N --exclude-sample <csv> (passed to the harness),
written to its own --out-name folder (10-15).

Usage: .venv/bin/python eval/select_checkpoint.py [--model MODEL [MODEL ...]] [--seed N] [--exclude-sample CSV] [--out-name NAME]
       .venv/bin/python eval/select_checkpoint.py --calibration-only <per_frame.csv>   (print G5 for one file)
"""

import argparse
import csv
import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))
import artifact_check as artifact  # noqa: E402

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
ONNX_DIR = ROOT / "ml/outputs/onnx"
RESULTS = ROOT / "eval/results"
PY = sys.executable
CANDIDATE_EVERY = 4000
HRFAE_EXPORT = ["--arch", "hrfae", "--fp32-only"]
# Per model: checkpoint folder, ONNX name prefix, extra export arguments, baseline exception allowed,
# G4 protocol ("gate_ref_20_89": 8-4, "own_race_20_69": 10-15), G5 calibration gate (10-19),
# G6 artifact gate with the exploitation monitor and discriminator probe (10-24, 10-26), visual gate (10-32).
MODELS = {
    "cgan": (ROOT / "ml/outputs/cgan_kaggle/cgan", "cgan_kaggle", [], True, "gate_ref_20_89", False, False, False),
    "hrfae": (ROOT / "ml/outputs/hrfae_kaggle/hrfae", "hrfae_kaggle", HRFAE_EXPORT, False, "own_race_20_69", False,
              False, False),
    "hrfae_age3": (ROOT / "ml/outputs/hrfae_age3_kaggle/hrfae", "hrfae_age3_kaggle", HRFAE_EXPORT, False,
                   "own_race_20_69", True, False, False),
    "hrfae_age10": (ROOT / "ml/outputs/hrfae_age10_kaggle/hrfae", "hrfae_age10_kaggle", HRFAE_EXPORT, False,
                    "own_race_20_69", True, False, False),
    "hrfae_v2": (ROOT / "ml/outputs/hrfae_v2_kaggle/hrfae", "hrfae_v2_kaggle", HRFAE_EXPORT, False,
                 "own_race_20_69", True, True, False),
    "hrfae_v3": (ROOT / "ml/outputs/hrfae_v3_kaggle/hrfae", "hrfae_v3_kaggle", HRFAE_EXPORT, False,
                 "own_race_20_69", True, True, True),
}
# Visual gate rule (10-32-1): per candidate, counts over the 10 fixed images.
VISUAL_Q1_MAX_YES, VISUAL_Q2_MAX_YES, VISUAL_Q3_MIN_YES, VISUAL_Q4_MIN_YES = 1, 0, 7, 9
VISUAL_IMAGES, VISUAL_SEED = 10, 0
VERDICT_COLUMNS = ["code", "image", "q1_artifact", "q2_painted", "q3_older", "q4_same", "note"]
MAIN_EXCLUSIONS = ROOT / "eval/lists/main_exclusions.csv"
CAL_MAX_GAP = 3.0
CAL_WINDOW = 2
# Asian report-only window (10-20); not a criterion.
ASIAN_WIDE_WINDOW = 5
CAL_TIE = 0.25
CAL_DECADES = [30, 40, 50, 60]
ACCEPTANCE = RESULTS / "mivolo_acceptance_val.csv"
TRAIN_MAX_AGE = 69
# 10-15: MiVOLO predicted on label age, real val faces with labels 20-69, per race. Fixed before measuring;
# own_race_references() recomputes them and stops on a mismatch.
REF_20_69 = {"White": 0.8082, "Black": 0.6855, "Asian": 0.8974, "Indian": 0.7503, "Others": 0.7011}
RACES = ["White", "Black", "Asian", "Indian", "Others"]
FRAMES, LIMIT = 15, 10
MAX_RANK_FAIL = 0.05
MAX_UNDETECTED = 0.05
MIN_SLOPE_RATIO = 0.5
MIN_N = 10
TIE = 0.01
# 7-6-2 new impostor baseline, pooled per race, p99.
IMPOSTOR_P99 = {"White": 0.166, "Black": 0.210, "Asian": 0.252, "Indian": 0.225, "Others": 0.200}


def run(cmd, log):
    with open(log, "w") as f:
        return subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=ROOT).returncode


def read_rows(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["race_name"] = RACES[int(r["race"])]
    return rows


def nanmedian(values):
    v = np.array([float(x) for x in values], dtype=float)
    v = v[~np.isnan(v)]
    return (float(np.median(v)) if len(v) else float("nan")), len(v)


def real_faces():
    """(label age, MiVOLO prediction, race name) for real val main faces (MiVOLO acceptance run)."""
    with open(MAIN_EXCLUSIONS) as f:
        excluded = {r["file"] for r in csv.DictReader(f) if r["split"] == "val"}
    with open(ACCEPTANCE) as f:
        return [(float(r["age"]), float(r["pred"]), RACES[int(r["race"])])
                for r in csv.DictReader(f) if r["file"] not in excluded]


def calibration(frame_path, race=None, window=CAL_WINDOW):
    """G5 per decade: {decade: (mean gap or None, frames used, frames in decade)} plus per-frame detail."""
    real = [(a, p) for a, p, rc in real_faces() if race is None or rc == race]
    gen = {}
    with open(frame_path) as f:
        for r in csv.DictReader(f):
            t, src = float(r["target_age"]), int(r["file"].split("_")[0])
            if t <= TRAIN_MAX_AGE and t >= src and (race is None or RACES[int(r["race"])] == race):
                gen.setdefault(t, []).append(float(r["pred_age"]))
    frames, decades = {}, {}
    for t in sorted(gen):
        ref = [p for a, p in real if abs(a - t) <= window]
        ok = len(gen[t]) >= MIN_N and len(ref) >= MIN_N
        frames[t] = (float(np.median(gen[t]) - np.median(ref)) if ok else None, len(gen[t]), len(ref))
    for d in CAL_DECADES:
        ts = [t for t in frames if int(t) // 10 * 10 == d]
        used = [frames[t][0] for t in ts if frames[t][0] is not None]
        decades[d] = (float(np.mean(used)) if used else None, len(used), len(ts))
    return decades, frames


def calibration_gate(frame_path):
    dec, frames = calibration(frame_path)
    ok = all(v[0] is not None and abs(v[0]) <= CAL_MAX_GAP for v in dec.values())
    asian, _ = calibration(frame_path, "Asian")
    asian_wide, _ = calibration(frame_path, "Asian", ASIAN_WIDE_WINDOW)
    worst = max(abs(v[0]) for v in dec.values()) if all(v[0] is not None for v in dec.values()) else float("inf")
    return {"decades": dec, "frames": frames, "asian": asian, "asian_wide": asian_wide, "max_gap": worst, "pass": ok}


def fmt_calibration(cal):
    fmt_gap = lambda v: "n < 10, not summarized" if v[0] is None else f"{v[0]:+.2f} ({v[1]}/{v[2]} frames)"
    lines = [f"  G5 calibration, aging frames, real faces t +/- {CAL_WINDOW} y, |gap| <= {CAL_MAX_GAP} per decade 30s-60s"]
    for d, v in cal["decades"].items():
        verdict = "FAIL" if v[0] is None or abs(v[0]) > CAL_MAX_GAP else "PASS"
        lines.append(f"     {d}s all    {fmt_gap(v)}  {verdict}   | Asian (report only) +/-{CAL_WINDOW} y "
                     f"{fmt_gap(cal['asian'][d])}, +/-{ASIAN_WIDE_WINDOW} y {fmt_gap(cal['asian_wide'][d])}")
    lines.append("     frames: " + ", ".join(f"{t:.1f} {'-' if g is None else f'{g:+.1f}'} (gen {ng}, real {nr})"
                                         for t, (g, ng, nr) in cal["frames"].items()))
    lines.append(f"  G5: {'PASS' if cal['pass'] else 'FAIL'}, max |gap| over 30s-60s {cal['max_gap']:.2f}")
    return "\n".join(lines)


def rank_calibrated(cands):
    """10-20: smallest max |calibration gap|; within CAL_TIE of the best, higher identity similarity."""
    best = min(c[1]["cal_max"] for c in cands)
    close = [c for c in cands if c[1]["cal_max"] <= best + CAL_TIE]
    return max(close, key=lambda c: c[1]["id_sim"])


def own_race_references():
    with open(ACCEPTANCE) as f:
        rows = [r for r in csv.DictReader(f) if int(r["age"]) <= TRAIN_MAX_AGE]
    got = {}
    for k, race in enumerate(RACES):
        sub = [r for r in rows if int(r["race"]) == k]
        got[race] = round(float(np.polyfit([float(r["age"]) for r in sub], [float(r["pred"]) for r in sub], 1)[0]), 4)
    if got != REF_20_69:
        raise SystemExit(f"reference slopes {got} != fixed {REF_20_69}")
    return got


def add_own_race_ratio(rows, frame_path):
    """Per image: slope of predicted on target age over frames with targets <= 69, / own-race reference."""
    by = {}
    with open(frame_path) as f:
        for r in csv.DictReader(f):
            if float(r["target_age"]) <= TRAIN_MAX_AGE:
                by.setdefault(r["file"], ([], []))
                by[r["file"]][0].append(float(r["target_age"]))
                by[r["file"]][1].append(float(r["pred_age"]))
    for r in rows:
        x, y = by[r["file"]]
        r["g4_ratio"] = float(np.polyfit(x, y, 1)[0]) / REF_20_69[r["race_name"]]
    return rows


def g4_table(rows, key):
    g4 = {}
    ratio_all, _ = nanmedian(r[key] for r in rows)
    g4["all"] = (ratio_all, len(rows), ratio_all >= MIN_SLOPE_RATIO)
    for race in RACES:
        sub = [r for r in rows if r["race_name"] == race]
        ratio, _ = nanmedian(r[key] for r in sub)
        g4[race] = (ratio, len(sub), (ratio >= MIN_SLOPE_RATIO) if len(sub) >= MIN_N else None)
    return g4


def gates(rows, g4_key="age_slope_ratio"):
    res = {"n": len(rows)}
    fails = sum(r["age_rank_failure"] == "True" for r in rows)
    res["G1"] = (fails / len(rows), fails / len(rows) <= MAX_RANK_FAIL)
    g2 = {}
    for name, sub in (("all", rows), ("Asian", [r for r in rows if r["race_name"] == "Asian"])):
        und = sum(int(r["id_frames_undetected"]) for r in sub)
        tot = sum(int(r["frames"]) for r in sub)
        g2[name] = (und / tot if tot else float("nan"), tot > 0 and und / tot <= MAX_UNDETECTED)
    res["G2"] = g2
    g3 = {}
    for race in RACES:
        sub = [r for r in rows if r["race_name"] == race]
        sim, n_sim = nanmedian(r["id_sim_mean"] for r in sub)
        if n_sim >= MIN_N:
            g3[race] = (sim, n_sim, IMPOSTOR_P99[race], sim > IMPOSTOR_P99[race])
        else:
            g3[race] = (sim, n_sim, IMPOSTOR_P99[race], None)
    g4 = g4_table(rows, g4_key)
    res["G3"], res["G4"] = g3, g4
    if g4_key != "age_slope_ratio":
        res["G4old"] = g4_table(rows, "age_slope_ratio")
    res["pass"] = (res["G1"][1] and all(v[1] for v in g2.values())
                   and all(v[3] is not False for v in g3.values()) and all(v[2] is not False for v in g4.values()))
    res["rho"], res["rho_n"] = nanmedian(r["age_rho"] for r in rows)
    res["id_sim"], _ = nanmedian(r["id_sim_mean"] for r in rows)
    return res


def fmt(res):
    lines = [f"  n {res['n']}  rank: median rho {res['rho']:.3f} (defined {res['rho_n']}), median identity {res['id_sim']:.3f}"]
    lines.append(f"  G1 rank failures {res['G1'][0]:.3f} (<= {MAX_RANK_FAIL})  {'PASS' if res['G1'][1] else 'FAIL'}")
    lines.append("  G2 undetected frames " + ", ".join(f"{k} {v[0]:.3f}" for k, v in res["G2"].items())
                 + f" (<= {MAX_UNDETECTED})  " + ("PASS" if all(v[1] for v in res["G2"].values()) else "FAIL"))
    for race, (sim, n, p99, ok) in res["G3"].items():
        verdict = "n < 10, not judged" if ok is None else ("PASS" if ok else "FAIL")
        lines.append(f"  G3 {race:<7} median identity {sim:.3f} (n {n}) > impostor p99 {p99}  {verdict}")
    for race, (ratio, n, ok) in res["G4"].items():
        verdict = "n < 10, not judged" if ok is None else ("PASS" if ok else "FAIL")
        old = f"  (old 8-4 G4, reference only: {res['G4old'][race][0]:.3f})" if "G4old" in res else ""
        lines.append(f"  G4 {race:<7} median slope ratio {ratio:.3f} (n {n}) >= {MIN_SLOPE_RATIO}  {verdict}{old}")
    lines.append(f"  ALL GATES: {'PASS' if res['pass'] else 'FAIL'}")
    return "\n".join(lines)


def rank(cands):
    best_rho = max(c[1]["rho"] for c in cands)
    close = [c for c in cands if c[1]["rho"] >= best_rho - TIE]
    return max(close, key=lambda c: c[1]["id_sim"])


def candidates(ckpt_dir):
    """Every CANDIDATE_EVERY steps plus the final checkpoint (8-4)."""
    steps = sorted(int(p.stem.split("_")[1]) for p in ckpt_dir.glob("step_*.pt"))
    if not steps:
        raise SystemExit(f"no checkpoints in {ckpt_dir}")
    return sorted({s for s in steps if s % CANDIDATE_EVERY == 0} | {steps[-1]})


def visual_stage1(out, evaluated):
    """Blinded sheets, the empty verdict form, the hidden key and the stage-1 state (10-32-1)."""
    vis, key_dir = out / "visual", out / "visual_key"
    vis.mkdir(exist_ok=True)
    key_dir.mkdir(exist_ok=True)
    order = list(range(len(evaluated)))
    random.Random(VISUAL_SEED).shuffle(order)
    codes = {}
    for n, k in enumerate(order, 1):
        (model, step), _ = evaluated[k]
        code = f"c{n}"
        codes[code] = (model, step)
        artifact.visual_sheet(ONNX_DIR / f"{MODELS[model][1]}_s{step:06d}.onnx", vis / f"{code}.png")
    with open(vis / "visual_verdicts.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(VERDICT_COLUMNS)
        for code in sorted(codes, key=lambda c: int(c[1:])):
            for image in range(1, VISUAL_IMAGES + 1):
                w.writerow([code, image, "", "", "", "", ""])
    with open(key_dir / "visual_key.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["code", "model", "step"])
        w.writerows([c, m, s] for c, (m, s) in codes.items())
    state = [{"model": m, "step": s, "pass": r["pass"], "cal_max": r.get("cal_max"), "id_sim": r["id_sim"]}
             for (m, s), r in evaluated]
    (out / "stage1_state.json").write_text(json.dumps(state, indent=1))
    return (f"\nSTAGE 1 DONE: {len(codes)} blinded sheets in {vis} (rows: 10 fixed inputs; columns: input, "
            f"target {artifact.VISUAL_TARGETS[0]}, target {artifact.VISUAL_TARGETS[1]}). Fill {vis / 'visual_verdicts.csv'} "
            f"(q1, q2: y/n; q3, q4: y/n/u), then rerun with --visual-verdicts. Do not open {key_dir} before judging.")


def visual_pass(rows):
    """10-32-1 rule over one code's rows; returns (pass, counts)."""
    yes = {q: sum(r[q] == "y" for r in rows) for q in ("q1_artifact", "q2_painted", "q3_older", "q4_same")}
    ok = (yes["q1_artifact"] <= VISUAL_Q1_MAX_YES and yes["q2_painted"] <= VISUAL_Q2_MAX_YES
          and yes["q3_older"] >= VISUAL_Q3_MIN_YES and yes["q4_same"] >= VISUAL_Q4_MIN_YES)
    return ok, yes


def visual_stage2(out, verdict_path):
    """Stage-1 state plus the filled verdicts -> evaluated candidates whose pass includes the visual gate."""
    state = json.loads((out / "stage1_state.json").read_text())
    with open(out / "visual_key" / "visual_key.csv") as f:
        key = {r["code"]: (r["model"], int(r["step"])) for r in csv.DictReader(f)}
    with open(verdict_path) as f:
        rows = list(csv.DictReader(f))
    allowed = {"q1_artifact": {"y", "n"}, "q2_painted": {"y", "n"}, "q3_older": {"y", "n", "u"}, "q4_same": {"y", "n", "u"}}
    problems = [f"{r['code']} image {r['image']}: {q}={r[q]!r}" for r in rows for q, ok in allowed.items()
                if r[q].strip().lower() not in ok]
    by_code = {}
    for r in rows:
        by_code.setdefault(r["code"], []).append({q: r[q].strip().lower() for q in allowed})
    for code in key:
        if len(by_code.get(code, [])) != VISUAL_IMAGES:
            problems.append(f"{code}: {len(by_code.get(code, []))} rows, expected {VISUAL_IMAGES}")
    if problems:
        raise SystemExit("verdict file incomplete or malformed, nothing ranked:\n  " + "\n  ".join(problems[:20]))
    lines = [f"\nVISUAL GATE (10-32-1: q1 y <= {VISUAL_Q1_MAX_YES}, q2 y <= {VISUAL_Q2_MAX_YES}, q3 y >= "
             f"{VISUAL_Q3_MIN_YES}, q4 y >= {VISUAL_Q4_MIN_YES} of {VISUAL_IMAGES}), verdicts {verdict_path}, key revealed:"]
    visual = {}
    for code in sorted(key, key=lambda c: int(c[1:])):
        ok, yes = visual_pass(by_code[code])
        visual[key[code]] = ok
        lines.append(f"  {code} = {key[code][0]} step {key[code][1]}: " + ", ".join(f"{q} y {n}" for q, n in yes.items())
                     + f" -> {'PASS' if ok else 'FAIL'}")
    evaluated = []
    for c in state:
        res = {"pass": c["pass"] and visual[(c["model"], c["step"])], "cal_max": c["cal_max"], "id_sim": c["id_sim"]}
        lines.append(f"  {c['model']} step {c['step']}: G1-G6 {'PASS' if c['pass'] else 'FAIL'}, visual "
                     f"{'PASS' if visual[(c['model'], c['step'])] else 'FAIL'} -> {'PASS' if res['pass'] else 'FAIL'}")
        evaluated.append(((c["model"], c["step"]), res))
    return evaluated, "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=list(MODELS), nargs="+", default=["cgan"],
                        help="one model, or several runs whose candidates are pooled (10-19)")
    parser.add_argument("--seed", type=int, default=0, help="harness sampling seed")
    parser.add_argument("--exclude-sample", default=None, help="CSV of images from an earlier sample to leave out")
    parser.add_argument("--out-name", default=None, help="results folder name (default <model>_selection)")
    parser.add_argument("--calibration-only", default=None, help="print G5 for one per-frame CSV and exit")
    parser.add_argument("--visual-verdicts", default=None,
                        help="stage 2 of the visual gate (hrfae_v3): the filled visual_verdicts.csv")
    args = parser.parse_args()
    if args.calibration_only:
        print(fmt_calibration(calibration_gate(Path(args.calibration_only))))
        return
    if any(len({MODELS[m][k] for m in args.model}) > 1 for k in (3, 5, 6, 7)):
        raise SystemExit("pooled models must share the same exception rule, G5, G6 and visual gate settings")
    visual_on = MODELS[args.model[0]][7]
    if args.visual_verdicts and not visual_on:
        raise SystemExit("--visual-verdicts applies only to models with the visual gate")
    ranker = rank_calibrated if MODELS[args.model[0]][5] else rank
    exception = MODELS[args.model[0]][3]
    out = RESULTS / (args.out_name or f"{'+'.join(args.model)}_selection")
    out.mkdir(parents=True, exist_ok=True)
    sample_args = ["--seed", str(args.seed)] + (["--exclude-sample", args.exclude_sample] if args.exclude_sample else [])
    report = [f"{' + '.join(args.model)} checkpoint selection (docs/model-plan.md 8-4, 10-6, 10-15, 10-19), val main set, "
              f"{FRAMES} frames, --limit {LIMIT}, seed {args.seed}, excluded sample: {args.exclude_sample or 'none'}"]
    if any(MODELS[m][4] == "own_race_20_69" for m in args.model):
        report.append(f"own-race reference slopes 20-69 (recomputed, match the fixed values): {own_race_references()}")
    evaluated = []
    stage2 = visual_on and args.visual_verdicts
    if stage2:
        evaluated, visual_report = visual_stage2(out, Path(args.visual_verdicts))
        report.append(visual_report)
    for model in ([] if stage2 else args.model):
        ckpt_dir, prefix, export_args, _, g4_mode, cal_on, g6_on, _ = MODELS[model]
        report.append(f"\nmodel {model}: G4 protocol {g4_mode}, G5 calibration {'on' if cal_on else 'off'}")
        for step in candidates(ckpt_dir):
            ckpt = ckpt_dir / f"step_{step:06d}.pt"
            onnx = ONNX_DIR / f"{prefix}_s{step:06d}.onnx"
            report.append(f"\ncandidate {model} step {step}")
            if run([PY, "ml/export_onnx.py", "--ckpt", str(ckpt), "--out", str(onnx), *export_args],
                   out / f"export_{prefix}_s{step:06d}.log"):
                report.append("  ONNX export or operator check FAILED: not evaluated")
                continue
            report.append("  ONNX export and operator check: passed")
            code = run([PY, "eval/harness.py", "--model", str(onnx), "--frames", str(FRAMES), "--limit", str(LIMIT),
                        *sample_args], out / f"harness_{prefix}_s{step:06d}.log")
            if code:
                report.append(f"  harness FAILED (exit {code}): not evaluated")
                continue
            rows = read_rows(RESULTS / f"{onnx.stem}_val_per_image.csv")
            frame_path = RESULTS / f"{onnx.stem}_val_per_frame.csv"
            if g4_mode == "own_race_20_69":
                res = gates(add_own_race_ratio(rows, frame_path), "g4_ratio")
            else:
                res = gates(rows)
            text = fmt(res)
            if cal_on:
                cal = calibration_gate(frame_path)
                res["pass"] = res["pass"] and cal["pass"]
                res["cal_max"] = cal["max_gap"]
                text += "\n" + fmt_calibration(cal)
            if g6_on:
                art = artifact.candidate_metrics(onnx, [r["file"] for r in rows], frame_path, DEVICE)
                res["pass"] = res["pass"] and art["g6_pass"]
                text += "\n" + artifact.fmt_candidate_metrics(art)
                text += f"\n  discriminator probe AUC (report only): {artifact.fmt_probe(artifact.d_probe(ckpt, DEVICE))}"
            if cal_on:
                text += f"\n  ALL GATES INCLUDING G5{' AND G6' if g6_on else ''}: {'PASS' if res['pass'] else 'FAIL'}"
            evaluated.append(((model, step), res))
            report.append(text)
            print(text, flush=True)

    if visual_on and not stage2:
        report.append(visual_stage1(out, evaluated))
        text = "\n".join(report) + "\n"
        (out / "selection_stage1.txt").write_text(text)
        print(text)
        return
    passing = [c for c in evaluated if c[1]["pass"]]
    if passing:
        chosen, label = ranker(passing), "selected (all gates passed)"
    elif evaluated and exception:
        chosen, label = rank(evaluated), "gate-failing baseline (no checkpoint passed all gates; 8-4 baseline-only exception)"
    elif evaluated:
        chosen, label = None, "no checkpoint passed all gates; no exception for this model (10-6): report and stop"
    else:
        chosen, label = None, "nothing evaluated"
    report.append("\npassing candidates: " + (", ".join(f"{m} {s}" for (m, s), _ in passing) or "none"))
    if chosen:
        (model, step), _ = chosen
        prefix, cal_on, g6_on = MODELS[model][1], MODELS[model][5], MODELS[model][6]
        report.append(f"CHOICE: {model} step {step}, {label}")
        onnx = ONNX_DIR / f"{prefix}_s{step:06d}.onnx"
        log = out / f"harness_full_{prefix}_s{step:06d}.log"
        code = run([PY, "eval/harness.py", "--model", str(onnx), "--frames", str(FRAMES)], log)
        report.append(f"full val main set and strict subset evaluation: exit {code}, log {log}")
        if cal_on and code == 0:
            cal = calibration_gate(RESULTS / f"{onnx.stem}_val_per_frame.csv")
            report.append("full val main set calibration:\n" + fmt_calibration(cal))
            if not cal["pass"]:
                report.append("FULL-SET G5 FAILED: the selected checkpoint is not confirmed. Report and stop (10-19).")
        if g6_on and code == 0:
            files = [r["file"] for r in read_rows(RESULTS / f"{onnx.stem}_val_per_image.csv")]
            art = artifact.candidate_metrics(onnx, files, RESULTS / f"{onnx.stem}_val_per_frame.csv", DEVICE)
            report.append("full val main set artifact gate and monitor:\n" + artifact.fmt_candidate_metrics(art))
            if not art["g6_pass"]:
                report.append("FULL-SET G6 FAILED: the selected checkpoint is not confirmed. Report and stop (10-26).")
    else:
        report.append(f"CHOICE: none ({label})")
    text = "\n".join(report) + "\n"
    (out / "selection.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
