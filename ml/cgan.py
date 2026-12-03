"""Minimal baseline: plain conditional GAN with the age concatenated as an input channel.

G(image, age) -> image. D(image, age) -> real/fake patch scores.
Losses: adversarial at a random target age + L1 reconstruction at the source age.

Smoke-test runs (few steps on MPS) only check that the code works. Their
results must not be used for any decision (hyperparameters, model size, ...).

Checkpoints (step_XXXXXX.pt) hold G, D, both optimizer states, the step, the arguments and the
versions, so --resume continues from the latest one. Epoch order, target ages and flips come
from seeded generators keyed by epoch and step, so a resumed run sees the same data order.

Usage:
  .venv/bin/python ml/cgan.py --steps 20                      (local smoke test)
  python ml/cgan.py --steps N --batch 64 --flip --ckpt-every 2000 --resume --device cuda \
      --workers 4 --data-dir <images> --out-dir <dir> --commit <hash>   (Kaggle, docs/model-plan.md 8)
"""

import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import UTKFace  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "outputs/cgan"


def age_channel(x, age):
    """[B,1,H,W] filled with age, built from x by mul/add so ONNX export has no ConstantOfShape."""
    return x[:, :1] * 0 + age.view(-1, 1, 1, 1)


def down(cin, cout, norm=True):
    layers = [nn.Conv2d(cin, cout, 4, 2, 1)]
    if norm:
        layers.append(nn.InstanceNorm2d(cout, affine=True))
    return nn.Sequential(*layers, nn.LeakyReLU(0.2))


def up(cin, cout):
    return nn.Sequential(
        nn.Upsample(scale_factor=2, mode="nearest"),
        nn.Conv2d(cin, cout, 3, 1, 1),
        nn.InstanceNorm2d(cout, affine=True),
        nn.ReLU(),
    )


class Generator(nn.Module):
    def __init__(self, ch=32):
        super().__init__()
        # 128 -> 16 -> 128
        self.enc = nn.Sequential(down(4, ch, norm=False), down(ch, ch * 2), down(ch * 2, ch * 4))
        self.dec = nn.Sequential(up(ch * 4 + 1, ch * 2), up(ch * 2, ch), up(ch, ch))
        self.out = nn.Conv2d(ch, 3, 3, 1, 1)

    def forward(self, image, age):
        h = self.enc(torch.cat([image, age_channel(image, age)], 1))
        h = self.dec(torch.cat([h, age_channel(h, age)], 1))
        return torch.tanh(self.out(h))


class Discriminator(nn.Module):
    def __init__(self, ch=32):
        super().__init__()
        self.net = nn.Sequential(
            down(4, ch, norm=False), down(ch, ch * 2), down(ch * 2, ch * 4), nn.Conv2d(ch * 4, 1, 3, 1, 1)
        )

    def forward(self, image, age):
        return self.net(torch.cat([image, age_channel(image, age)], 1))


def versions(commit):
    import platform

    import torchvision

    info = {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__),
        "cuda": str(torch.version.cuda),
        "cudnn": str(torch.backends.cudnn.version()) if torch.backends.cudnn.is_available() else "none",
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
        "commit": str(commit),
    }
    # Plain strings only, so checkpoints load with torch.load(weights_only=True).
    return info


def step_generator(seed, step):
    """Per-step CPU generator, so target ages and flips do not depend on where a run resumed."""
    return torch.Generator().manual_seed(seed * 10_000_019 + step)


def latest_checkpoint(out_dir):
    ckpts = sorted(out_dir.glob("step_*.pt"))
    return ckpts[-1] if ckpts else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--l1", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--flip", action="store_true", help="random horizontal flip, p 0.5, train only")
    parser.add_argument("--ckpt-every", type=int, default=0, help="save step_XXXXXX.pt every N steps (0: only at the end)")
    parser.add_argument("--resume", action="store_true", help="continue from the latest step_*.pt in --out-dir")
    parser.add_argument("--out-dir", default=str(OUT_DIR))
    parser.add_argument("--data-dir", default=None, help="aligned images (default: ml/data.py DATA_DIR)")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--commit", default=None, help="git commit of this code, stored in checkpoints")
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    dev = torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ds = UTKFace("train") if args.data_dir is None else UTKFace("train", data_dir=args.data_dir)
    per_epoch = len(ds) // args.batch
    G, D = Generator().to(dev), Discriminator().to(dev)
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
    print(f"train images {len(ds)}, {per_epoch} steps per epoch, versions {meta}")

    def save(path):
        torch.save({"G": G.state_dict(), "D": D.state_dict(), "opt_g": opt_g.state_dict(),
                    "opt_d": opt_d.state_dict(), "step": step, "args": vars(args), "versions": meta,
                    "torch": str(torch.__version__)}, path)
        print(f"saved {path}")

    t0, s0 = time.time(), step
    while step < args.steps:
        # Fixed order per epoch; a resumed run skips the batches this epoch already used.
        epoch, start = divmod(step, per_epoch)
        order = torch.randperm(len(ds), generator=torch.Generator().manual_seed(args.seed * 1000 + epoch))
        sampler = order[start * args.batch: per_epoch * args.batch].tolist()
        loader = DataLoader(ds, batch_size=args.batch, sampler=sampler, drop_last=True, num_workers=args.workers)
        for x, a, _ in loader:
            g = step_generator(args.seed, step)
            # Target ages are drawn uniformly in normalized space [-1, 1].
            t = (torch.rand(a.shape, generator=g) * 2 - 1).to(dev)
            if args.flip:
                mask = torch.rand(x.shape[0], generator=g) < 0.5
                x = torch.where(mask.view(-1, 1, 1, 1), x.flip(-1), x)
            x, a = x.to(dev), a.to(dev)

            fake = G(x, t)
            loss_d = F.relu(1 - D(x, a)).mean() + F.relu(1 + D(fake.detach(), t)).mean()
            opt_d.zero_grad()
            loss_d.backward()
            opt_d.step()

            loss_adv = -D(fake, t).mean()
            loss_rec = F.l1_loss(G(x, a), x)
            loss_g = loss_adv + args.l1 * loss_rec
            opt_g.zero_grad()
            loss_g.backward()
            opt_g.step()

            step += 1
            if step % args.log_every == 0 or step == args.steps:
                rate = (time.time() - t0) / (step - s0)
                print(f"step {step} d {loss_d.item():.3f} g_adv {loss_adv.item():.3f} rec {loss_rec.item():.3f} "
                      f"sec/step {rate:.4f}", flush=True)
            if args.ckpt_every and step % args.ckpt_every == 0:
                save(out_dir / f"step_{step:06d}.pt")
            if step >= args.steps:
                break

    if not args.ckpt_every or step % args.ckpt_every:
        save(out_dir / f"step_{step:06d}.pt")


if __name__ == "__main__":
    main()
