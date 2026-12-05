"""Report the 65-year human check (docs/model-plan.md 10-8 decision 3, 10-17), after labeling.

Joins the exported labels (items.csv) with the hidden key (key.csv) and only now runs MiVOLO,
on the same 128px PNGs the labeler saw. Definitions fixed before computing (10-17):
  younger / on target / older  = "50s or younger" / "60s" / "70s or older", shares over all items
  hidden over-aging            = generated items MiVOLO reads at <= 69 that the labeler put in "70s or older",
                                 share over all 50 generated items; flag "over-aging suspected" if >= 25%
  95% intervals                = Clopper-Pearson (exact binomial)
"50s or younger" among generated items is reported as an observation only (no criterion).

Usage: .venv/bin/python eval/human_check_65_report.py
"""

import csv
import sys
from collections import Counter
from math import comb
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))
from age_eval import MivoloAge  # noqa: E402

DIR = ROOT / "eval/results/labeling/aging_check_65"
LABELS = ["50s or younger", "60s", "70s or older", "not a usable face", "unsure"]
RACES = ["White", "Black", "Asian", "Indian", "Others"]
FLAG = 0.25
TARGET_DECADE_MAX = 69


def binom_cdf(k, n, p):
    return sum(comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1))


def clopper_pearson(k, n, alpha=0.05):
    """Exact 95% interval by bisection on the binomial CDF."""
    def solve(f):
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if f(mid) else (lo, mid)
        return (lo + hi) / 2
    low = 0.0 if k == 0 else solve(lambda p: 1 - binom_cdf(k - 1, n, p) < alpha / 2)
    high = 1.0 if k == n else solve(lambda p: binom_cdf(k, n, p) > alpha / 2)
    return low, high


def share(k, n):
    lo, hi = clopper_pearson(k, n)
    return f"{k:3d}/{n:<3d} {k / n:6.1%}  [{lo:5.1%}, {hi:5.1%}]"


def main():
    with open(DIR / "items.csv") as f:
        labels = {r["item_id"]: r["label"] for r in csv.DictReader(f)}
    with open(DIR / "key.csv") as f:
        key = list(csv.DictReader(f))
    missing = [k["item_id"] for k in key if labels.get(k["item_id"]) not in LABELS]
    if missing:
        raise SystemExit(f"{len(missing)} items without a valid label: {missing[:5]}")

    images = torch.stack([torch.from_numpy(np.asarray(Image.open(DIR / "items" / f"{k['item_id']}.png").convert("RGB"),
                                                      dtype=np.float32).transpose(2, 0, 1) / 127.5 - 1) for k in key])
    mivolo = MivoloAge(device="mps" if torch.backends.mps.is_available() else "cpu")
    preds = mivolo.predict(images).numpy()
    rows = [dict(k, label=labels[k["item_id"]], mivolo=float(p)) for k, p in zip(key, preds)]
    with open(DIR / "report_rows.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    out = ["65-year human check (docs/model-plan.md 10-8, 10-17), selected HRFAE checkpoint 16k, val main set",
           "single rater (planning owner); MiVOLO run after labeling on the labeled PNGs", ""]
    for kind, title in (("generated", "Generated items, target 65"), ("control", "Real 60s faces (controls)")):
        sub = [r for r in rows if r["kind"] == kind]
        out += [f"{title}: n {len(sub)}", "  label distribution, share over all items [95% CI]"]
        c = Counter(r["label"] for r in sub)
        out += [f"    {lab:<18} {share(c[lab], len(sub))}" for lab in LABELS]
        out.append(f"  MiVOLO median {np.median([r['mivolo'] for r in sub]):.1f}, "
                   f"share read <= {TARGET_DECADE_MAX}: {sum(r['mivolo'] <= TARGET_DECADE_MAX for r in sub)}/{len(sub)}")
        out += ["  per race (small n; one rater):",
                f"    {'race':<7} {'n':>3} " + " ".join(f"{lab[:10]:>10}" for lab in LABELS) + "  MiVOLO median"]
        for race in RACES:
            rs = [r for r in sub if r["race"] == race]
            if not rs:
                continue
            cr = Counter(r["label"] for r in rs)
            note = "  (main audience)" if race == "Asian" else ""
            out.append(f"    {race:<7} {len(rs):>3} " + " ".join(f"{cr[lab]:>10}" for lab in LABELS)
                       + f"  {np.median([r['mivolo'] for r in rs]):12.1f}{note}")
        out.append("")

    gen = [r for r in rows if r["kind"] == "generated"]
    hidden = [r for r in gen if r["mivolo"] <= TARGET_DECADE_MAX and r["label"] == "70s or older"]
    rate = len(hidden) / len(gen)
    out += ["Hidden over-aging (MiVOLO <= 69, labeled '70s or older'), share over all generated items",
            f"  {share(len(hidden), len(gen))}  flag at >= {FLAG:.0%}: "
            + ("OVER-AGING SUSPECTED for the 60s target" if rate >= FLAG else "not flagged"),
            "  per race: " + ", ".join(f"{race} {sum(r['race'] == race for r in hidden)}/{sum(r['race'] == race for r in gen)}"
                                       for race in RACES), ""]
    young = [r for r in gen if r["label"] == "50s or younger"]
    out += ["Observation only (no criterion): generated items labeled '50s or younger'",
            f"  {share(len(young), len(gen))}",
            "  per race: " + ", ".join(f"{race} {sum(r['race'] == race for r in young)}/{sum(r['race'] == race for r in gen)}"
                                       for race in RACES),
            f"  MiVOLO on these items: median {np.median([r['mivolo'] for r in young]):.1f}, "
            f"read <= 59: {sum(r['mivolo'] < 60 for r in young)}/{len(young)}" if young else "  none"]
    text = "\n".join(out) + "\n"
    (DIR / "report.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    assert abs(clopper_pearson(5, 10)[0] - 0.1871) < 1e-3 and abs(clopper_pearson(5, 10)[1] - 0.8129) < 1e-3
    main()
