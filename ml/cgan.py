"""Minimal baseline: plain conditional GAN with the age concatenated as an input channel.

G(image, age) -> image. D(image, age) -> real/fake patch scores.
Losses: adversarial at a random target age + L1 reconstruction at the source age.

Smoke-test runs (few steps on MPS) only check that the code works. Their
results must not be used for any decision (hyperparameters, model size, ...).

Usage: .venv/bin/python ml/cgan.py --steps 20
"""

import argparse
import sys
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--l1", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    dev = torch.device(args.device)
    loader = DataLoader(UTKFace("train"), batch_size=args.batch, shuffle=True, drop_last=True)
    G, D = Generator().to(dev), Discriminator().to(dev)
    opt_g = torch.optim.Adam(G.parameters(), args.lr, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(D.parameters(), args.lr, betas=(0.5, 0.999))

    step = 0
    while step < args.steps:
        for x, a, _ in loader:
            x, a = x.to(dev), a.to(dev)
            # Target ages are drawn uniformly in normalized space [-1, 1].
            t = torch.rand_like(a) * 2 - 1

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
            print(f"step {step} d {loss_d.item():.3f} g_adv {loss_adv.item():.3f} rec {loss_rec.item():.3f}")
            if step >= args.steps:
                break

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt = OUT_DIR / "smoke.pt"
    torch.save(
        {"G": G.state_dict(), "D": D.state_dict(), "args": vars(args), "torch": str(torch.__version__)}, ckpt
    )
    print(f"saved {ckpt}")


if __name__ == "__main__":
    main()
