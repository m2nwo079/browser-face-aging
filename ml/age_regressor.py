"""Training-loss age regressor (docs/model-plan.md 4-3, 9).

TRAINING LOSS ONLY. Never use this model for evaluation, checkpoint selection or any
reported number: age evaluation stays with MiVOLO (docs/model-plan.md 4-6).

ResNet-18 from ImageNet weights, 128px aligned faces in [-1, 1], scalar age in years, L1.
Trains on the deduplicated train split, early-stops on the val main set
(val minus eval/lists/main_exclusions.csv). Never touches test.
After training, the best checkpoint is scored against the 9-5 acceptance criteria.

Usage:
  .venv/bin/python ml/age_regressor.py --commit <hash>                (full run, docs 9)
  .venv/bin/python ml/age_regressor.py --epochs 2 --out-dir <tmp>     (smoke: save and reload check)
  .venv/bin/python ml/age_regressor.py --report-only                  (re-score best.pt)
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torch.utils.data import DataLoader
from torchvision.transforms import functional as TF

sys.path.insert(0, str(Path(__file__).resolve().parent))
import age as age_mod  # noqa: E402
from cgan import versions  # noqa: E402
from data import UTKFace  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "ml/outputs/age_regressor"
MAIN_EXCLUSIONS = ROOT / "eval/lists/main_exclusions.csv"
RACES = ["White", "Black", "Asian", "Indian", "Others"]
DECADES = [20, 30, 40, 50, 60, 70, 80]
# Acceptance limits, fixed before training (docs/model-plan.md 9-5, approved 2026-12-04).
MAE_LIMIT = 6.0
BIAS_LIMIT = 5.0
DECADE_MIN_N = 30
CELL_MIN_N = 10


def blur(x):
    """Gaussian blur, kernel 5, sigma 1.0 (docs/model-plan.md 10-23-1). Shared with eval/artifact_check.py."""
    return TF.gaussian_blur(x, [5, 5], [1.0, 1.0])


def downup(x):
    """Bilinear 128 -> 64 (antialias) -> 128 (docs/model-plan.md 10-23-1). Shared with eval/artifact_check.py."""
    return F.interpolate(F.interpolate(x, size=64, mode="bilinear", antialias=True), size=128, mode="bilinear")


class AgeRegressor(nn.Module):
    """[B,3,128,128] in [-1, 1] -> [B] age in years. Normalization is inside so gradients reach the input."""

    def __init__(self, pretrained=True):
        super().__init__()
        weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.net = torchvision.models.resnet18(weights=weights)
        self.net.fc = nn.Linear(self.net.fc.in_features, 1)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        x = ((x + 1) / 2 - self.mean) / self.std
        return self.net(x).squeeze(1)


def val_main_set():
    with open(MAIN_EXCLUSIONS) as f:
        exclude = {r["file"] for r in csv.DictReader(f) if r["split"] == "val"}
    return UTKFace("val", exclude=exclude)


@torch.no_grad()
def predict(model, ds, dev, workers):
    """Rows of (file, label age, race, predicted age) in dataset order."""
    model.eval()
    preds, labels, races = [], [], []
    for x, a, r in DataLoader(ds, batch_size=256, num_workers=workers):
        preds.append(model(x.to(dev)).cpu())
        labels.append(age_mod.denormalize(a.squeeze(1)))
        races.append(r)
    preds, labels, races = torch.cat(preds), torch.cat(labels), torch.cat(races)
    return [(row["file"], float(l), int(r), float(p)) for row, l, r, p in zip(ds.rows, labels, races, preds)]


def stats(errs):
    t = torch.tensor(errs)
    sd = float(t.std()) if len(errs) > 1 else float("nan")
    return f"{float(t.abs().mean()):6.2f} {float(t.mean()):+7.2f} {sd:6.2f}"


def report(rows):
    """Print the 9-5 acceptance result. Returns (overall pass, failing decades)."""
    err = {i: p - l for i, (_, l, _, p) in enumerate(rows)}
    decade = {i: min(int(l) // 10 * 10, 80) for i, (_, l, _, _) in enumerate(rows)}
    race = {i: RACES[r] for i, (_, _, r, _) in enumerate(rows)}

    def pick(cond):
        return [err[i] for i in err if cond(i)]

    print("age regressor acceptance (docs/model-plan.md 9-5), val main set, predicted - label, years")
    print("NOTE: agreement with UTKFace labels (DEX estimates checked by humans), not true age accuracy")
    print("NOTE: training loss only, never used for evaluation")
    overall = pick(lambda i: True)
    mae = float(torch.tensor(overall).abs().mean())
    ok = mae <= MAE_LIMIT
    print(f"\noverall  n {len(overall)}  MAE/bias/SD {stats(overall)}  MAE <= {MAE_LIMIT}: {'PASS' if ok else 'FAIL'}")

    print(f"\ndecade      n    MAE    bias     SD  |bias| <= {BIAS_LIMIT} (judged when n >= {DECADE_MIN_N})")
    failing = []
    for d in DECADES:
        e = pick(lambda i: decade[i] == d)
        if len(e) < DECADE_MIN_N:
            print(f"{d}s   {len(e):6d}  not judged (n < {DECADE_MIN_N})")
            continue
        bias = float(torch.tensor(e).mean())
        verdict = "PASS" if abs(bias) <= BIAS_LIMIT else "FAIL"
        if verdict == "FAIL":
            failing.append(f"{d}s")
        print(f"{d}s   {len(e):6d} {stats(e)}  {verdict}")

    print("\nrace        n    MAE    bias     SD  (reported only, no criterion)")
    for rc in RACES:
        e = pick(lambda i: race[i] == rc)
        note = "  (main audience, always reported separately)" if rc == "Asian" else ""
        print(f"{rc:8s} {len(e):5d} {stats(e)}{note}")

    print(f"\ndecade race        n    MAE    bias     SD  (summarized when n >= {CELL_MIN_N})")
    for d in DECADES:
        for rc in RACES:
            e = pick(lambda i: decade[i] == d and race[i] == rc)
            body = stats(e) if len(e) >= CELL_MIN_N else f"n < {CELL_MIN_N}, not summarized"
            print(f"{d}s    {rc:8s} {len(e):5d} {body}")

    print(f"\nRESULT: overall MAE {'PASS' if ok else 'FAIL'}; decades over the bias limit: {', '.join(failing) or 'none'}")
    if not ok:
        print("Regressor NOT adopted (9-5). Report and stop; the limit is not relaxed.")
    else:
        print("Regressor adopted as the training-loss age model.")
        if failing:
            print("Bias-failing decades are recorded; the HRFAE-style evaluation must include a human")
            print("visual check of outputs targeting them (9-5 decision 2026-12-04).")
    return ok, failing


def write_rows(rows, path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "age", "race", "pred"])
        w.writerows((fl, f"{l:.0f}", RACES[r], f"{p:.3f}") for fl, l, r, p in rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=5, help="stop after this many epochs without a better val MAE")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out-dir", default=str(OUT_DIR))
    parser.add_argument("--commit", default=None, help="git commit of this code, stored in the checkpoint")
    parser.add_argument("--report-only", action="store_true", help="score best.pt in --out-dir, no training")
    parser.add_argument("--aug", choices=["none", "blur-downup"], default="none",
                        help="blur-downup: per train image, none, blur or downup with p 1/3 each (docs 10-24)")
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    dev = torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_path = out_dir / "best.pt"
    val = val_main_set()

    if not args.report_only:
        train = UTKFace("train")
        model = AgeRegressor().to(dev)
        opt = torch.optim.Adam(model.parameters(), lr=args.lr)
        loader = DataLoader(train, batch_size=args.batch, shuffle=True, drop_last=True, num_workers=args.workers,
                            generator=torch.Generator().manual_seed(args.seed))
        flip_gen = torch.Generator().manual_seed(args.seed + 1)
        aug_gen = torch.Generator().manual_seed(args.seed + 2)
        meta = versions(args.commit)
        print(f"train {len(train)} images, val main {len(val)} images, {len(loader)} steps per epoch, versions {meta}")
        best, since = float("inf"), 0
        for epoch in range(1, args.epochs + 1):
            model.train()
            t0, total = time.perf_counter(), 0.0
            for x, a, _ in loader:
                # Horizontal flip, p 0.5, train only (docs/model-plan.md 9-2).
                mask = torch.rand(len(x), generator=flip_gen) < 0.5
                x = torch.where(mask.view(-1, 1, 1, 1), x.flip(-1), x)
                if args.aug == "blur-downup":
                    # Train only (docs/model-plan.md 10-24): 0 keep, 1 blur, 2 downup, p 1/3 each.
                    pick = torch.randint(0, 3, (len(x),), generator=aug_gen).view(-1, 1, 1, 1)
                    x = torch.where(pick == 1, blur(x), torch.where(pick == 2, downup(x), x))
                target = age_mod.denormalize(a.squeeze(1))
                loss = (model(x.to(dev)) - target.to(dev)).abs().mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += loss.item()
            rows = predict(model, val, dev, args.workers)
            val_mae = sum(abs(p - l) for _, l, _, p in rows) / len(rows)
            better = val_mae < best
            print(f"epoch {epoch:3d}  train L1 {total / len(loader):.3f}  val main MAE {val_mae:.3f}"
                  f"  {time.perf_counter() - t0:.0f}s{'  best' if better else ''}", flush=True)
            if better:
                best, since = val_mae, 0
                torch.save({"model": model.state_dict(), "epoch": epoch, "val_mae": val_mae,
                            "args": vars(args), "versions": meta, "init": "ResNet18_Weights.IMAGENET1K_V1"}, best_path)
            else:
                since += 1
                if since >= args.patience:
                    print(f"early stop: no better val MAE for {args.patience} epochs")
                    break

    # Score the saved best checkpoint (also checks that it reloads with weights_only).
    ckpt = torch.load(best_path, map_location="cpu", weights_only=True)
    model = AgeRegressor(pretrained=False)
    model.load_state_dict(ckpt["model"])
    model.to(dev)
    print(f"\nbest checkpoint: epoch {ckpt['epoch']}, val main MAE at save {ckpt['val_mae']:.3f}")
    rows = predict(model, val, dev, args.workers)
    write_rows(rows, out_dir / "val_main_predictions.csv")
    report(rows)


if __name__ == "__main__":
    main()
