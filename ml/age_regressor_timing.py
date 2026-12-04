"""Timing-only run for the age regressor plan (docs/model-plan.md 9-4). Not training.

Random-init ResNet-18 (speed does not depend on weight values), batch 64, 128px, Adam, L1.
Outputs are not saved or interpreted; only seconds per step are printed.

Usage: .venv/bin/python ml/age_regressor_timing.py [device, default mps] [loader workers, default 0]
"""

import sys
import time
from pathlib import Path

import torch
import torchvision
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import UTKFace  # noqa: E402


def main():
    STEPS, WARMUP, BATCH = 60, 10, 64
    device = sys.argv[1] if len(sys.argv) > 1 else "mps"
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 0

    torch.manual_seed(0)
    net = torchvision.models.resnet18(weights=None)
    net.fc = torch.nn.Linear(net.fc.in_features, 1)
    net.to(device).train()
    opt = torch.optim.Adam(net.parameters(), lr=1e-4)

    ds = UTKFace("train")
    loader = DataLoader(ds, batch_size=BATCH, shuffle=True, drop_last=True, num_workers=workers)
    print(f"device {device}, workers {workers}, train images {len(ds)}, steps per epoch {len(ds) // BATCH}")

    it = iter(loader)
    for step in range(STEPS):
        if step == WARMUP:
            if device == "mps":
                torch.mps.synchronize()
            t0 = time.perf_counter()
        x, a, _ = next(it)
        x, a = x.to(device), a.to(device)
        loss = (net(x) - a).abs().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    if device == "mps":
        torch.mps.synchronize()
    sec = (time.perf_counter() - t0) / (STEPS - WARMUP)
    print(f"train: {sec:.4f} s/step over {STEPS - WARMUP} steps (after {WARMUP} warmup)")

    # Forward-only pass over the whole val split (1,897 images) to time one early-stopping check.
    net.eval()
    val = UTKFace("val")
    vloader = DataLoader(val, batch_size=256, num_workers=workers)
    t0 = time.perf_counter()
    n = 0
    with torch.no_grad():
        for x, a, _ in vloader:
            net(x.to(device))
            n += len(x)
    if device == "mps":
        torch.mps.synchronize()
    print(f"val forward: {time.perf_counter() - t0:.1f} s for {n} images")


if __name__ == "__main__":
    main()
