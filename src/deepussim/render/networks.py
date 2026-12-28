"""CUT networks (pure PyTorch): ResNet generator, PatchGAN discriminator, PatchNCE MLP.

Single-channel in / out. The generator can return the features of its encoder next to the picture
(``layers``), or stop after them (``encode_only``): the PatchNCE loss compares them. Module layout is kept stable so trained
``generator.pt`` checkpoints load with ``load_state_dict``.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _norm(c: int) -> nn.Module:
    return nn.InstanceNorm2d(c, affine=False, track_running_stats=False)


class ResnetBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.ReflectionPad2d(1), nn.Conv2d(dim, dim, 3), _norm(dim), nn.ReLU(True),
            nn.ReflectionPad2d(1), nn.Conv2d(dim, dim, 3), _norm(dim),
        )

    def forward(self, x):
        return x + self.conv(x)


class ResnetGenerator(nn.Module):
    """Image -> image translator: 2x down, ``n_blocks`` residual blocks, 2x up, tanh."""

    def __init__(self, in_nc: int = 1, out_nc: int = 1, ngf: int = 64, n_blocks: int = 9):
        super().__init__()
        layers = [nn.ReflectionPad2d(3), nn.Conv2d(in_nc, ngf, 7), _norm(ngf), nn.ReLU(True)]
        mult = 1
        for _ in range(2):
            layers += [nn.Conv2d(ngf * mult, ngf * mult * 2, 3, stride=2, padding=1),
                       _norm(ngf * mult * 2), nn.ReLU(True)]
            mult *= 2
        layers += [ResnetBlock(ngf * mult) for _ in range(n_blocks)]
        for _ in range(2):
            layers += [nn.ConvTranspose2d(ngf * mult, ngf * mult // 2, 3, stride=2, padding=1,
                                          output_padding=1),
                       _norm(ngf * mult // 2), nn.ReLU(True)]
            mult //= 2
        layers += [nn.ReflectionPad2d(3), nn.Conv2d(ngf, out_nc, 7), nn.Tanh()]
        self.model = nn.ModuleList(layers)

    def forward(self, x, layers=None, encode_only: bool = False):
        if not layers:
            for m in self.model:
                x = m(x)
            return x
        feats, layers = [], set(layers)
        for i, m in enumerate(self.model):
            x = m(x)
            if i in layers:
                feats.append(x)
            if encode_only and i >= max(layers):
                return feats
        return x, feats


class NLayerDiscriminator(nn.Module):
    """PatchGAN: real/fake score per overlapping patch."""

    def __init__(self, in_nc: int = 1, ndf: int = 64, n_layers: int = 3):
        super().__init__()
        seq = [nn.Conv2d(in_nc, ndf, 4, stride=2, padding=1), nn.LeakyReLU(0.2, True)]
        mult = 1
        for n in range(1, n_layers):
            prev, mult = mult, min(2 ** n, 8)
            seq += [nn.Conv2d(ndf * prev, ndf * mult, 4, stride=2, padding=1), _norm(ndf * mult),
                    nn.LeakyReLU(0.2, True)]
        prev, mult = mult, min(2 ** n_layers, 8)
        seq += [nn.Conv2d(ndf * prev, ndf * mult, 4, stride=1, padding=1), _norm(ndf * mult),
                nn.LeakyReLU(0.2, True), nn.Conv2d(ndf * mult, 1, 4, stride=1, padding=1)]
        self.model = nn.Sequential(*seq)

    def forward(self, x):
        return self.model(x)


class PatchSampleMLP(nn.Module):
    """Sample patch locations per feature map, project with a 2-layer MLP, L2-normalise.

    MLPs are created lazily (channel counts are known at the first call); returning the patch
    ids lets the paired feature map be sampled at the same locations.
    """

    def __init__(self, nc: int = 256):
        super().__init__()
        self.nc = nc
        self.mlps = nn.ModuleDict()

    def _mlp(self, key: str, in_c: int, device) -> nn.Module:
        if key not in self.mlps:
            self.mlps[key] = nn.Sequential(nn.Linear(in_c, self.nc), nn.ReLU(),
                                           nn.Linear(self.nc, self.nc)).to(device)
        return self.mlps[key]

    def forward(self, feats, num_patches: int = 256, patch_ids=None):
        out, ids = [], []
        for i, f in enumerate(feats):
            B, C, H, W = f.shape
            f = f.permute(0, 2, 3, 1).reshape(B, H * W, C)
            pid = (patch_ids[i] if patch_ids is not None
                   else torch.randperm(H * W, device=f.device)[:min(num_patches, H * W)])
            x = self._mlp(str(i), C, f.device)(f[:, pid, :].reshape(-1, C))
            out.append(F.normalize(x, dim=1))
            ids.append(pid)
        return out, ids
