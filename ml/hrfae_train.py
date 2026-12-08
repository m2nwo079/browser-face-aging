"""Train the HRFAE-style model (ml/hrfae.py), as approved in docs/model-plan.md 10.

Losses (10-2, 10-8):
  D: LSGAN, (D(real) - 1)^2 + D(fake)^2, plus R1 on real images, gamma/2 * E[|grad_x D(x)|^2], gamma 10
  G: LSGAN (D(fake) - 1)^2
     + 10 * L1 reconstruction G(x, source age) vs x                (source age = UTKFace label)
     + age weight * |R(T(G(x, t))) - t| / 34.5                       (R = frozen age regressor, t in years)
T is the identity, or with --age-transform blur-downup one of blur or downup per image, p 1/2 each
(v2, docs/model-plan.md 10-26, 10-27). No identity loss. The discriminator is unconditional;
--d-no-bn drops its BatchNorm (v2). --d-scales 2 (v3, docs 10-31) uses one BatchNorm-free PatchGAN at
128 px and one at 64 px: LSGAN terms and R1 (each discriminator on the real images) are averaged over
the scales. With --d-scales 1 the losses are computed exactly as before.

At every checkpoint a grid PNG (grid_XXXXXX.png) shows 10 fixed train images (ages 20-39, two per
race, seed 0): input, target 45, target 65 (v3, docs 10-31). It is for viewing only; nothing reads it.

Target ages (10-11): integers 20-69. With probability 0.5 from the ages at least 25 years away
from the source (paper rule), otherwise uniform over 20-69. The I/O contract stays 20-89.

The age regressor is training loss only. Its checkpoint must match the pinned SHA-256 or the run
stops. Pinned: the blur/downup-augmented regressor (docs 10-24-3, 10-25-2). Runs v1, w3 and w10
used the 9-6 regressor (REGRESSOR_9_6), kept here for the diagnostics in eval/. Its weights are frozen and it stays in eval mode.

Checkpoints (step_XXXXXX.pt) hold G, D, both optimizer states, the step, the arguments, the
versions and the regressor hash, so --resume continues from the latest one. Data order, target
ages and flips come from seeded generators keyed by epoch and step, so a resumed run sees the
same data.

Usage:
  .venv/bin/python ml/hrfae_train.py --steps 4                     (local smoke test, MPS)
  python ml/hrfae_train.py --steps N --ckpt-every 2000 --resume --device cuda --workers 4 \
      --data-dir <images> --regressor <best.pt> --out-dir <dir> --commit <hash>   (Kaggle, docs 10-5)
"""

import argparse
import hashlib
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
import age as age_mod  # noqa: E402
from age_regressor import AgeRegressor, blur, downup  # noqa: E402
from cgan import latest_checkpoint, step_generator, versions  # noqa: E402
from data import UTKFace  # noqa: E402
from hrfae import Discriminator, Generator, MultiScaleDiscriminator  # noqa: E402

ML = Path(__file__).resolve().parent
OUT_DIR = ML / "outputs/hrfae"
REGRESSOR = ML / "outputs/age_regressor_aug/best.pt"
# docs/model-plan.md 10-24-3, pinned for v2 (10-25-2, 10-27).
REGRESSOR_SHA256 = "f0402a0d6849a75e813f7f0c3f5d7f710890ddab950f57040a6d0a14fdba9671"
# docs/model-plan.md 9-6: the regressor of runs v1, w3 and w10.
REGRESSOR_9_6 = ML / "outputs/age_regressor/best.pt"
REGRESSOR_9_6_SHA256 = "41ae21e863b235687ef851d8bd5fbe2ac772f42431d01776d8a059dfa2a2c388"
TARGET_MIN, TARGET_MAX = 20, 69
AGE_HALF_RANGE = 34.5


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_regressor(path, dev, pinned=REGRESSOR_SHA256):
    got = sha256(path)
    if got != pinned:
        raise SystemExit(f"age regressor sha256 {got} != pinned {pinned}. Not training.")
    R = AgeRegressor(pretrained=False)
    R.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model"])
    R.eval().requires_grad_(False)
    return R.to(dev)


def draw_targets(src_years, g, gap_prob, gap):
    """Target ages in years: with probability gap_prob at least `gap` years from the source, else uniform."""
    out = []
    for s in src_years.round().long().tolist():
        if torch.rand(1, generator=g).item() < gap_prob:
            choices = [t for t in range(TARGET_MIN, TARGET_MAX + 1) if abs(t - s) >= gap]
        else:
            choices = list(range(TARGET_MIN, TARGET_MAX + 1))
        out.append(choices[torch.randint(len(choices), (1,), generator=g).item()])
    return torch.tensor(out, dtype=torch.float32)


def d_loss(D, real, fake, r1):
    """LSGAN discriminator loss and R1 on the real images, averaged over scales; one scale: the v1/v2 formula."""
    d_real = D(real)
    if not isinstance(d_real, list):
        grad, = torch.autograd.grad(d_real.sum(), real, create_graph=True)
        loss_r1 = r1 / 2 * grad.pow(2).flatten(1).sum(1).mean()
        return (d_real - 1).pow(2).mean() + D(fake).pow(2).mean() + loss_r1, loss_r1
    r1s = [r1 / 2 * torch.autograd.grad(d.sum(), real, create_graph=True)[0].pow(2).flatten(1).sum(1).mean()
           for d in d_real]
    loss_r1 = sum(r1s) / len(r1s)
    terms = [(d - 1).pow(2).mean() + f.pow(2).mean() for d, f in zip(d_real, D(fake))]
    return sum(terms) / len(terms) + loss_r1, loss_r1


def g_adv(D, fake):
    out = D(fake)
    if not isinstance(out, list):
        return (out - 1).pow(2).mean()
    return sum((o - 1).pow(2).mean() for o in out) / len(out)


GRID_TARGETS = (45, 65)


def grid_inputs(ds, seed=0):
    """10 fixed train images for the checkpoint grids: ages 20-39, two per race, by file name with a seeded pick."""
    rng, chosen = random.Random(seed), []
    for race in range(5):
        pool = sorted((i for i, r in enumerate(ds.rows) if 20 <= int(r["age"]) <= 39 and int(r["race"]) == race),
                      key=lambda i: ds.rows[i]["file"])
        chosen += rng.sample(pool, 2)
    return torch.stack([ds[i][0] for i in chosen])


@torch.no_grad()
def save_grid(G, x, dev, path):
    cols = [x] + [G(x.to(dev), age_mod.normalize(torch.full((len(x), 1), float(t), device=dev))).cpu()
                  for t in GRID_TARGETS]
    img = torch.cat([torch.cat(list(c), dim=1) for c in cols], dim=2)
    Image.fromarray(((img.clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).numpy()).save(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--rec", type=float, default=10.0, help="reconstruction weight")
    parser.add_argument("--age", type=float, default=1.0, help="age loss weight")
    parser.add_argument("--r1", type=float, default=10.0, help="R1 gamma")
    parser.add_argument("--gap-prob", type=float, default=0.5, help="share of targets drawn with the gap rule (10-11)")
    parser.add_argument("--gap", type=int, default=25)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-flip", action="store_true", help="disable the train-only horizontal flip")
    parser.add_argument("--age-transform", choices=["none", "blur-downup"], default="none",
                        help="blur-downup: blur or downup (p 1/2 each) on generated images before the age loss (v2)")
    parser.add_argument("--d-no-bn", action="store_true", help="discriminator without BatchNorm (v2)")
    parser.add_argument("--d-scales", type=int, choices=[1, 2], default=1,
                        help="2: PatchGANs at 128 and 64 px (v3, BatchNorm-free, requires --d-no-bn)")
    parser.add_argument("--ckpt-every", type=int, default=0, help="save step_XXXXXX.pt every N steps (0: only at the end)")
    parser.add_argument("--resume", action="store_true", help="continue from the latest step_*.pt in --out-dir")
    parser.add_argument("--out-dir", default=str(OUT_DIR))
    parser.add_argument("--data-dir", default=None, help="aligned images (default: ml/data.py DATA_DIR)")
    parser.add_argument("--regressor", default=str(REGRESSOR))
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--commit", default=None, help="git commit of this code, stored in checkpoints")
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    dev = torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    R = load_regressor(args.regressor, dev)
    ds = UTKFace("train") if args.data_dir is None else UTKFace("train", data_dir=args.data_dir)
    per_epoch = len(ds) // args.batch
    if args.d_scales > 1 and not args.d_no_bn:
        raise SystemExit("--d-scales 2 is defined without BatchNorm (docs 10-31): add --d-no-bn")
    G = Generator().to(dev)
    D = (MultiScaleDiscriminator(args.d_scales, bn=False) if args.d_scales > 1 else Discriminator(bn=not args.d_no_bn)).to(dev)
    grid_x = grid_inputs(ds)
    # Paper: Adam, lr 1e-4; betas are not stated, so the 8-3 values are used (10-5).
    opt_g = torch.optim.Adam(G.parameters(), args.lr, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(D.parameters(), args.lr, betas=(0.5, 0.999))

    step = 0
    if args.resume and (ckpt := latest_checkpoint(out_dir)) is not None:
        state = torch.load(ckpt, map_location=dev, weights_only=True)
        G.load_state_dict(state["G"])
        D.load_state_dict(state["D"])
        opt_g.load_state_dict(state["opt_g"])
        opt_d.load_state_dict(state["opt_d"])
        step = state["step"]
        print(f"resumed from {ckpt} at step {step}")
    meta = versions(args.commit)
    print(f"train images {len(ds)}, {per_epoch} steps per epoch, regressor sha256 ok, versions {meta}")

    def save(path):
        torch.save({"G": G.state_dict(), "D": D.state_dict(), "opt_g": opt_g.state_dict(),
                    "opt_d": opt_d.state_dict(), "step": step, "args": vars(args), "versions": meta,
                    "torch": str(torch.__version__), "regressor_sha256": REGRESSOR_SHA256}, path)
        print(f"saved {path}")

    G.train()
    D.train()
    t0, s0 = time.time(), step
    while step < args.steps:
        # Fixed order per epoch; a resumed run skips the batches this epoch already used.
        epoch, start = divmod(step, per_epoch)
        order = torch.randperm(len(ds), generator=torch.Generator().manual_seed(args.seed * 1000 + epoch))
        sampler = order[start * args.batch: per_epoch * args.batch].tolist()
        loader = DataLoader(ds, batch_size=args.batch, sampler=sampler, drop_last=True, num_workers=args.workers)
        for x, a, _ in loader:
            g = step_generator(args.seed, step)
            src_years = age_mod.denormalize(a.squeeze(1))
            t_years = draw_targets(src_years, g, args.gap_prob, args.gap)
            if not args.no_flip:
                mask = torch.rand(x.shape[0], generator=g) < 0.5
                x = torch.where(mask.view(-1, 1, 1, 1), x.flip(-1), x)
            x, a = x.to(dev), a.to(dev)
            t_years = t_years.to(dev)
            t = age_mod.normalize(t_years).view(-1, 1)

            fake = G(x, t)
            # Discriminator: LSGAN plus R1 on real images.
            real = x.detach().requires_grad_(True)
            loss_d, loss_r1 = d_loss(D, real, fake.detach(), args.r1)
            opt_d.zero_grad()
            loss_d.backward()
            opt_d.step()

            # Generator: adversarial, reconstruction at the source age, frozen-regressor age loss.
            loss_adv = g_adv(D, fake)
            loss_rec = F.l1_loss(G(x, a), x)
            seen = fake
            if args.age_transform == "blur-downup":
                # v2 (docs 10-27): always one of the two, so hatching cannot pay off on any sample.
                use_blur = (torch.rand(fake.shape[0], generator=g) < 0.5).to(dev).view(-1, 1, 1, 1)
                seen = torch.where(use_blur, blur(fake), downup(fake))
            loss_age = (R(seen) - t_years).abs().mean() / AGE_HALF_RANGE
            loss_g = loss_adv + args.rec * loss_rec + args.age * loss_age
            opt_g.zero_grad()
            loss_g.backward()
            opt_g.step()

            step += 1
            if step % args.log_every == 0 or step == args.steps:
                rate = (time.time() - t0) / (step - s0)
                print(f"step {step} d {loss_d.item():.3f} r1 {loss_r1.item():.3f} g_adv {loss_adv.item():.3f} "
                      f"rec {loss_rec.item():.3f} age {loss_age.item():.3f} sec/step {rate:.4f}", flush=True)
            if args.ckpt_every and step % args.ckpt_every == 0:
                save(out_dir / f"step_{step:06d}.pt")
                save_grid(G, grid_x, dev, out_dir / f"grid_{step:06d}.png")
            if step >= args.steps:
                break

    if not args.ckpt_every or step % args.ckpt_every:
        save(out_dir / f"step_{step:06d}.pt")
        save_grid(G, grid_x, dev, out_dir / f"grid_{step:06d}.png")


if __name__ == "__main__":
    main()
