"""Acceptance test for the evaluation age model (MiVOLO volo_d1, IMDB-cleaned, face-only)
on the original val images, following docs/model-plan.md section 4-6.

Criteria were fixed before measuring and must not be changed after seeing results:
  - overall MAE <= 7.0 years
  - per decade |bias| <= 5.0 years, judged only for decades with >= 30 images
If the overall MAE fails, the evaluator is not adopted and age accuracy is "not measured".

UTKFace labels are DEX estimates checked by humans, so this measures agreement
with UTKFace labels, not true age accuracy.

Scoring condition: the evaluator will score 128px generated images in [-1, 1].
So val originals (aligned mirror crops, no re-cropping) are loaded through
ml/data.py (resized to 128px, [-1, 1]) and fed through exactly the same
MivoloAge.predict path that generated images will use.

Usage: .venv/bin/python eval/age_eval.py [--limit 0] [--device mps]
"""

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ml"))
from data import UTKFace  # noqa: E402

CKPT = ROOT / "ml/models/model_only_age_imdb_4.29.pth.tar"
OUT_DIR = ROOT / "eval/results"
RACES = ["White", "Black", "Asian", "Indian", "Others"]

MAE_LIMIT = 7.0
BIAS_LIMIT = 5.0
MIN_DECADE_N = 30
ASSUMED_SD = 7.0


class MivoloAge:
    """MiVOLO face-only age model, built from the model definition only (no detector, no ultralytics)."""

    def __init__(self, ckpt=CKPT, device="cpu"):
        from mivolo.model.create_timm_model import create_model
        from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD

        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        assert state["no_gender"] and not state["with_persons_model"], "expected the face-only age checkpoint"
        self.min_age, self.max_age, self.avg_age = state["min_age"], state["max_age"], state["avg_age"]
        # Same rule as mivolo Meta: input size from the positional embedding grid.
        self.size = state["state_dict"]["pos_embed"].shape[1] * 16
        self.device = torch.device(device)
        self.model = create_model(
            model_name=f"mivolo_d1_{self.size}",
            num_classes=1,
            in_chans=3,
            pretrained=False,
            checkpoint_path=str(ckpt),
            filter_keys=["fds."],
        ).to(self.device).eval()
        self.mean = torch.tensor(IMAGENET_DEFAULT_MEAN).view(1, 3, 1, 1).to(self.device)
        self.std = torch.tensor(IMAGENET_DEFAULT_STD).view(1, 3, 1, 1).to(self.device)

    @torch.no_grad()
    def predict(self, images):
        """images: float tensor [B,3,H,W] RGB in [-1,1] (generator output range), square.

        Returns real ages [B]. The raw model output is denormalized with the
        min/max/avg age stored in the checkpoint, as mivolo does.
        """
        x = (images.to(self.device) + 1) / 2
        # Square input, so mivolo's letterbox is a plain linear resize.
        x = torch.nn.functional.interpolate(x, size=(self.size, self.size), mode="bilinear", align_corners=False)
        out = self.model((x - self.mean) / self.std).view(-1)
        return (out * (self.max_age - self.min_age) + self.avg_age).cpu()


def stats(errors):
    e = np.array(errors)
    return len(e), np.abs(e).mean(), e.mean(), e.std()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0, help="first N val images only (smoke test), 0 = all")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = parser.parse_args()

    ds = UTKFace("val")
    rows = ds.rows[: args.limit] if args.limit else ds.rows

    model = MivoloAge(device=args.device)
    preds = []
    for i in range(0, len(rows), args.batch):
        idx = range(i, min(i + args.batch, len(rows)))
        preds += model.predict(torch.stack([ds[j][0] for j in idx])).tolist()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "mivolo_acceptance_val.csv"
    by_decade, by_race, all_err = defaultdict(list), defaultdict(list), []
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "age", "race", "pred", "error"])
        for r, p in zip(rows, preds):
            age, err = int(r["age"]), p - int(r["age"])
            w.writerow([r["file"], age, r["race"], f"{p:.2f}", f"{err:.2f}"])
            by_decade[age // 10 * 10].append(err)
            by_race[RACES[int(r["race"])]].append(err)
            all_err.append(err)

    print("MiVOLO volo_d1 IMDB-cleaned, face-only, on val originals downscaled to 128px (generated-image path)")
    print("NOTE: labels are DEX estimates checked by humans -> agreement with UTKFace labels, not true age accuracy")
    if args.limit:
        print(f"SMOKE TEST on {len(rows)} images only. Not an acceptance result.")
    n, mae, bias, sd = stats(all_err)
    mae_pass = mae <= MAE_LIMIT
    print(f"\noverall  n {n}  MAE {mae:.2f}  bias {bias:+.2f}  SD {sd:.2f} (assumed {ASSUMED_SD})")
    print(f"overall MAE <= {MAE_LIMIT}: {'PASS' if mae_pass else 'FAIL'}")

    print(f"\n{'decade':<8}{'n':>5}{'MAE':>7}{'bias':>8}{'SD':>7}  bias |.| <= {BIAS_LIMIT}")
    low_conf = []
    for d in sorted(by_decade):
        n, mae_d, bias_d, sd_d = stats(by_decade[d])
        if n < MIN_DECADE_N:
            verdict = f"not judgeable (n < {MIN_DECADE_N})"
        elif abs(bias_d) <= BIAS_LIMIT:
            verdict = "PASS"
        else:
            verdict = "FAIL -> low confidence"
            low_conf.append(d)
        print(f"{d}s{'':<5}{n:>5}{mae_d:>7.2f}{bias_d:>+8.2f}{sd_d:>7.2f}  {verdict}")

    print(f"\n{'race':<8}{'n':>5}{'MAE':>7}{'bias':>8}{'SD':>7}  (reported only, no criterion)")
    for race in RACES:
        if by_race.get(race):
            n, mae_r, bias_r, sd_r = stats(by_race[race])
            print(f"{race:<8}{n:>5}{mae_r:>7.2f}{bias_r:>+8.2f}{sd_r:>7.2f}")

    print()
    if args.limit:
        print("RESULT: none (smoke test). Run without --limit for the acceptance decision.")
    elif not mae_pass:
        print("RESULT: evaluator NOT adopted. Report age accuracy as 'not measured'. Reopen evaluator search.")
    else:
        print("RESULT: evaluator adopted.")
        if low_conf:
            print(f"Low-confidence decades in every report: {', '.join(f'{d}s' for d in low_conf)}")
    print(f"wrote {out}")


if __name__ == "__main__":
    assert stats([-2, 2])[1:3] == (2.0, 0.0), "MAE uses abs error, bias keeps sign"
    sys.exit(main())
