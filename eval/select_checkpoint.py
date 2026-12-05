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

A fresh sample disjoint from an earlier one: --seed N --exclude-sample <csv> (passed to the harness),
written to its own --out-name folder (10-15).

Usage: .venv/bin/python eval/select_checkpoint.py [--model cgan|hrfae] [--seed N] [--exclude-sample CSV] [--out-name NAME]
"""

import argparse

import csv
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ONNX_DIR = ROOT / "ml/outputs/onnx"
RESULTS = ROOT / "eval/results"
PY = sys.executable
CANDIDATE_EVERY = 4000
# Per model: checkpoint folder, ONNX name prefix, extra export arguments, baseline exception allowed,
# G4 protocol ("gate_ref_20_89": 8-4, "own_race_20_69": 10-15).
MODELS = {
    "cgan": (ROOT / "ml/outputs/cgan_kaggle/cgan", "cgan_kaggle", [], True, "gate_ref_20_89"),
    "hrfae": (ROOT / "ml/outputs/hrfae_kaggle/hrfae", "hrfae_kaggle", ["--arch", "hrfae", "--fp32-only"], False,
              "own_race_20_69"),
}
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=list(MODELS), default="cgan")
    parser.add_argument("--seed", type=int, default=0, help="harness sampling seed")
    parser.add_argument("--exclude-sample", default=None, help="CSV of images from an earlier sample to leave out")
    parser.add_argument("--out-name", default=None, help="results folder name (default <model>_selection)")
    args = parser.parse_args()
    ckpt_dir, prefix, export_args, exception, g4_mode = MODELS[args.model]
    out = RESULTS / (args.out_name or f"{args.model}_selection")
    out.mkdir(parents=True, exist_ok=True)
    sample_args = ["--seed", str(args.seed)] + (["--exclude-sample", args.exclude_sample] if args.exclude_sample else [])
    report = [f"{args.model} checkpoint selection (docs/model-plan.md 8-4, 10-6, 10-15), val main set, "
              f"{FRAMES} frames, --limit {LIMIT}, seed {args.seed}, excluded sample: {args.exclude_sample or 'none'}, "
              f"G4 protocol {g4_mode}"]
    if g4_mode == "own_race_20_69":
        report.append(f"own-race reference slopes 20-69 (recomputed, match the fixed values): {own_race_references()}")
    evaluated = []
    for step in candidates(ckpt_dir):
        ckpt = ckpt_dir / f"step_{step:06d}.pt"
        onnx = ONNX_DIR / f"{prefix}_s{step:06d}.onnx"
        report.append(f"\ncandidate step {step}")
        if run([PY, "ml/export_onnx.py", "--ckpt", str(ckpt), "--out", str(onnx), *export_args],
               out / f"export_s{step:06d}.log"):
            report.append("  ONNX export or operator check FAILED: not evaluated")
            continue
        report.append("  ONNX export and operator check: passed")
        code = run([PY, "eval/harness.py", "--model", str(onnx), "--frames", str(FRAMES), "--limit", str(LIMIT),
                    *sample_args], out / f"harness_s{step:06d}.log")
        if code:
            report.append(f"  harness FAILED (exit {code}): not evaluated")
            continue
        rows = read_rows(RESULTS / f"{onnx.stem}_val_per_image.csv")
        if g4_mode == "own_race_20_69":
            res = gates(add_own_race_ratio(rows, RESULTS / f"{onnx.stem}_val_per_frame.csv"), "g4_ratio")
        else:
            res = gates(rows)
        evaluated.append((step, res))
        report.append(fmt(res))
        print("\n".join(report[-1:]), flush=True)

    passing = [c for c in evaluated if c[1]["pass"]]
    if passing:
        chosen, label = rank(passing), "selected (all gates passed)"
    elif evaluated and exception:
        chosen, label = rank(evaluated), "gate-failing baseline (no checkpoint passed all gates; 8-4 baseline-only exception)"
    elif evaluated:
        chosen, label = None, "no checkpoint passed all gates; no exception for this model (10-6): report and stop"
    else:
        chosen, label = None, "nothing evaluated"
    report.append("\npassing candidates: " + (", ".join(str(c[0]) for c in passing) or "none"))
    if chosen:
        report.append(f"CHOICE: step {chosen[0]}, {label}")
        onnx = ONNX_DIR / f"{prefix}_s{chosen[0]:06d}.onnx"
        log = out / f"harness_full_s{chosen[0]:06d}.log"
        code = run([PY, "eval/harness.py", "--model", str(onnx), "--frames", str(FRAMES)], log)
        report.append(f"full val main set and strict subset evaluation: exit {code}, log {log}")
    else:
        report.append(f"CHOICE: none ({label})")
    text = "\n".join(report) + "\n"
    (out / "selection.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
