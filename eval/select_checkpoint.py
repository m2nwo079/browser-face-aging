"""Checkpoint selection for the plain cGAN baseline, exactly as fixed in docs/model-plan.md 8-4.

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
Selection: among passing candidates the highest overall median rho; within 0.01 of the best,
the higher overall median identity similarity. Baseline-only exception (8-4): if none passes,
the same ranking over all evaluated candidates, labeled "gate-failing baseline".
The selected checkpoint is then evaluated on the full val main set and strict subset.

Usage: .venv/bin/python eval/select_checkpoint.py
"""

import csv
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CKPT_DIR = ROOT / "ml/outputs/cgan_kaggle/cgan"
ONNX_DIR = ROOT / "ml/outputs/onnx"
RESULTS = ROOT / "eval/results"
OUT = RESULTS / "cgan_selection"
PY = sys.executable
CANDIDATES = [4000, 8000, 12000, 16000, 20000, 24000, 28000, 30000]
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


def gates(rows):
    res = {"n": len(rows)}
    fails = sum(r["age_rank_failure"] == "True" for r in rows)
    res["G1"] = (fails / len(rows), fails / len(rows) <= MAX_RANK_FAIL)
    g2 = {}
    for name, sub in (("all", rows), ("Asian", [r for r in rows if r["race_name"] == "Asian"])):
        und = sum(int(r["id_frames_undetected"]) for r in sub)
        tot = sum(int(r["frames"]) for r in sub)
        g2[name] = (und / tot if tot else float("nan"), tot > 0 and und / tot <= MAX_UNDETECTED)
    res["G2"] = g2
    g3, g4 = {}, {}
    ratio_all, _ = nanmedian(r["age_slope_ratio"] for r in rows)
    g4["all"] = (ratio_all, len(rows), ratio_all >= MIN_SLOPE_RATIO)
    for race in RACES:
        sub = [r for r in rows if r["race_name"] == race]
        sim, n_sim = nanmedian(r["id_sim_mean"] for r in sub)
        if n_sim >= MIN_N:
            g3[race] = (sim, n_sim, IMPOSTOR_P99[race], sim > IMPOSTOR_P99[race])
        else:
            g3[race] = (sim, n_sim, IMPOSTOR_P99[race], None)
        ratio, _ = nanmedian(r["age_slope_ratio"] for r in sub)
        g4[race] = (ratio, len(sub), (ratio >= MIN_SLOPE_RATIO) if len(sub) >= MIN_N else None)
    res["G3"], res["G4"] = g3, g4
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
        lines.append(f"  G4 {race:<7} median slope ratio {ratio:.3f} (n {n}) >= {MIN_SLOPE_RATIO}  {verdict}")
    lines.append(f"  ALL GATES: {'PASS' if res['pass'] else 'FAIL'}")
    return "\n".join(lines)


def rank(cands):
    best_rho = max(c[1]["rho"] for c in cands)
    close = [c for c in cands if c[1]["rho"] >= best_rho - TIE]
    return max(close, key=lambda c: c[1]["id_sim"])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    report = [f"cGAN checkpoint selection (docs/model-plan.md 8-4), val main set, {FRAMES} frames, --limit {LIMIT}, seed 0"]
    evaluated = []
    for step in CANDIDATES:
        ckpt = CKPT_DIR / f"step_{step:06d}.pt"
        onnx = ONNX_DIR / f"cgan_kaggle_s{step:06d}.onnx"
        report.append(f"\ncandidate step {step}")
        if run([PY, "ml/export_onnx.py", "--ckpt", str(ckpt), "--out", str(onnx)], OUT / f"export_s{step:06d}.log"):
            report.append("  ONNX export or operator check FAILED: not evaluated")
            continue
        report.append("  ONNX export and operator check: passed")
        code = run([PY, "eval/harness.py", "--model", str(onnx), "--frames", str(FRAMES), "--limit", str(LIMIT)],
                   OUT / f"harness_s{step:06d}.log")
        if code:
            report.append(f"  harness FAILED (exit {code}): not evaluated")
            continue
        res = gates(read_rows(RESULTS / f"{onnx.stem}_val_per_image.csv"))
        evaluated.append((step, res))
        report.append(fmt(res))
        print("\n".join(report[-1:]), flush=True)

    passing = [c for c in evaluated if c[1]["pass"]]
    if passing:
        chosen, label = rank(passing), "selected (all gates passed)"
    elif evaluated:
        chosen, label = rank(evaluated), "gate-failing baseline (no checkpoint passed all gates; 8-4 baseline-only exception)"
    else:
        chosen, label = None, "nothing evaluated"
    report.append("\npassing candidates: " + (", ".join(str(c[0]) for c in passing) or "none"))
    if chosen:
        report.append(f"CHOICE: step {chosen[0]}, {label}")
        onnx = ONNX_DIR / f"cgan_kaggle_s{chosen[0]:06d}.onnx"
        code = run([PY, "eval/harness.py", "--model", str(onnx), "--frames", str(FRAMES)], OUT / f"harness_full_s{chosen[0]:06d}.log")
        report.append(f"full val main set and strict subset evaluation: exit {code}, log {OUT / f'harness_full_s{chosen[0]:06d}.log'}")
    else:
        report.append(f"CHOICE: none ({label})")
    text = "\n".join(report) + "\n"
    (OUT / "selection.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
