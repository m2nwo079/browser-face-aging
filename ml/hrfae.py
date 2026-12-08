"""HRFAE-style age transformer at 128px, reimplemented from the paper text only
(Yao et al., "High Resolution Face Age Editing", arXiv 2005.04410 v1, Sec. 3.2, Table 2).
No code or weights from the official repository are used. docs/model-plan.md 10.

Generator: encoder (9x9 s1 32, 3x3 s2 64 [skip 1], 3x3 s2 128 [skip 2], 4 residual blocks)
-> channel-wise modulation by w = MLP(normalized age) in [0, 1]^128 -> decoder
(concat skip 2, upsample, conv 64, concat skip 1, upsample, conv 32, 9x9 conv 3, tanh).
The paper feeds a one-hot age to one linear layer; the I/O contract takes one normalized
scalar, so a small MLP maps it to the 128 channel weights (docs 10-1).

Discriminator: unconditional PatchGAN, six 4x4 convs (strides 2,2,2,2,1,1), as in the
paper's Sec. 4.5 choice (docs 10-8 decision 1). MultiScaleDiscriminator (v3, docs 10-31): the same
PatchGAN at 128 px and at 64 px (2x2 average pooling), one output per scale.

Spectral norm wraps every conv except the generator's last one (paper Sec. 4.2).
strip_spectral_norm() folds it into plain weights before ONNX export.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import parametrize
from torch.nn.utils.parametrizations import spectral_norm

CH = 128


def sn_conv(cin, cout, k, stride, sn, padding=0):
    c = nn.Conv2d(cin, cout, k, stride, padding)
    return spectral_norm(c) if sn else c


def block(cin, cout, k, stride, sn):
    """Reflection pad, conv, InstanceNorm, LeakyReLU 0.2 (paper Table 2)."""
    return nn.Sequential(
        nn.ReflectionPad2d(k // 2),
        sn_conv(cin, cout, k, stride, sn),
        nn.InstanceNorm2d(cout, affine=True),
        nn.LeakyReLU(0.2),
    )


class Residual(nn.Module):
    def __init__(self, c, sn):
        super().__init__()
        self.body = nn.Sequential(
            block(c, c, 3, 1, sn),
            nn.ReflectionPad2d(1),
            sn_conv(c, c, 3, 1, sn),
            nn.InstanceNorm2d(c, affine=True),
        )

    def forward(self, x):
        return x + self.body(x)


class Generator(nn.Module):
    def __init__(self, sn=True, hidden=64):
        super().__init__()
        self.enc1 = nn.Sequential(block(3, 32, 9, 1, sn), block(32, 64, 3, 2, sn))
        self.enc2 = block(64, CH, 3, 2, sn)
        self.res = nn.Sequential(*[Residual(CH, sn) for _ in range(4)])
        self.mod = nn.Sequential(nn.Linear(1, hidden), nn.LeakyReLU(0.2), nn.Linear(hidden, CH), nn.Sigmoid())
        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        self.dec1 = block(2 * CH, 64, 3, 1, sn)
        self.dec2 = block(2 * 64, 32, 3, 1, sn)
        # Last conv: no spectral norm, no norm layer (paper Table 2 caption, Sec. 4.2).
        self.out = nn.Sequential(nn.ReflectionPad2d(4), nn.Conv2d(32, 3, 9, 1), nn.Tanh())

    def forward(self, image, age):
        skip1 = self.enc1(image)
        skip2 = self.enc2(skip1)
        # Channel weights from the normalized age; a plain Mul, so ONNX needs no ConstantOfShape.
        w = self.mod(age.view(-1, 1)).view(-1, CH, 1, 1)
        h = self.res(skip2) * w
        h = self.dec1(self.up(torch.cat([h, skip2], 1)))
        h = self.dec2(self.up(torch.cat([h, skip1], 1)))
        return self.out(h)


class Discriminator(nn.Module):
    """Unconditional PatchGAN: 32, 64, 128, 256, 512, 1 channels, padding 1, BatchNorm, LeakyReLU 0.2.
    At 128px the patch map is 6x6. bn=False drops BatchNorm (v2, docs/model-plan.md 10-26, 10-27)."""

    def __init__(self, sn=True, bn=True):
        super().__init__()
        layers, cin = [], 3
        for i, (cout, stride) in enumerate([(32, 2), (64, 2), (128, 2), (256, 2), (512, 1)]):
            layers.append(sn_conv(cin, cout, 4, stride, sn, padding=1))
            if i > 0 and bn:
                layers.append(nn.BatchNorm2d(cout))
            layers.append(nn.LeakyReLU(0.2))
            cin = cout
        layers.append(sn_conv(cin, 1, 4, 1, sn, padding=1))
        self.net = nn.Sequential(*layers)

    def forward(self, image):
        return self.net(image)


class MultiScaleDiscriminator(nn.Module):
    """v3 (docs/model-plan.md 10-31): one PatchGAN per scale; scale k sees the image average-pooled k times."""

    def __init__(self, scales=2, sn=True, bn=False):
        super().__init__()
        self.ds = nn.ModuleList(Discriminator(sn=sn, bn=bn) for _ in range(scales))

    def forward(self, image):
        outs = []
        for d in self.ds:
            outs.append(d(image))
            image = F.avg_pool2d(image, 2)
        return outs


def strip_spectral_norm(model):
    """Fold spectral norm into plain conv weights (call in eval mode, before export)."""
    for m in model.modules():
        if parametrize.is_parametrized(m, "weight"):
            parametrize.remove_parametrizations(m, "weight", leave_parametrized=True)
    return model


if __name__ == "__main__":
    G, D = Generator(), Discriminator()
    x, a = torch.rand(2, 3, 128, 128) * 2 - 1, torch.tensor([-1.0, 1.0])
    y = G(x, a)
    assert y.shape == x.shape and y.abs().max() <= 1
    assert D(y).shape == (2, 1, 6, 6), D(y).shape
    assert Discriminator(bn=False)(y).shape == (2, 1, 6, 6)
    assert [o.shape for o in MultiScaleDiscriminator()(y)] == [(2, 1, 6, 6), (2, 1, 2, 2)]
    G.eval()
    with torch.no_grad():
        before = G(x, a)
        after = strip_spectral_norm(G)(x, a)
    assert not any(parametrize.is_parametrized(m) for m in G.modules())
    assert torch.allclose(before, after, atol=1e-6), (before - after).abs().max()
    print("ok")
