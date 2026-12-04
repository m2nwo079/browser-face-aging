"""Parameter count, weight size and MACs per 128px image for the HRFAE-style generator
(ml/hrfae.py, export form without spectral norm) next to the plain cGAN generator.
docs/model-plan.md 10-1. Random weights; nothing is trained or saved.

Usage: .venv/bin/python ml/hrfae_count.py
"""

import sys
from pathlib import Path

import torch
from torch.utils.flop_counter import FlopCounterMode

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cgan  # noqa: E402
import hrfae  # noqa: E402


def count(name, G):
    G.eval()
    params = sum(p.numel() for p in G.parameters())
    with FlopCounterMode(display=False) as fc, torch.no_grad():
        G(torch.zeros(1, 3, 128, 128), torch.zeros(1))
    # FlopCounterMode counts a multiply-add as 2 FLOPs.
    gmacs = fc.get_total_flops() / 2 / 1e9
    print(f"{name:12s} params {params:>9,d}  fp32 {params * 4 / 1e6:5.2f} MB  fp16 {params * 2 / 1e6:5.2f} MB  {gmacs:.3f} GMACs")


if __name__ == "__main__":
    torch.manual_seed(0)
    count("hrfae G", hrfae.strip_spectral_norm(hrfae.Generator().eval()))
    count("cgan G", cgan.Generator())
    print(f"hrfae D params {sum(p.numel() for p in hrfae.Discriminator().parameters()):,d} (training only, not exported)")
