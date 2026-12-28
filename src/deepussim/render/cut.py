"""CUT (contrastive unpaired translation) with a paired term.

Generator loss::

    L_G = L_GAN(G, D) + lambda_NCE * PatchNCE(x, G(x)) [+ PatchNCE(y, G(y))]
          + lambda_pair * L1(blur(G(x)), blur(y_paired))

PatchNCE pulls each output patch toward the input patch at the same location and away from the others: the
structure of the input is kept. That needs no pairs, but it cannot tell how *bright* a tissue echoes. The paired
term does: it asks for the brightness of the real frame, blurred over 17 px (2.8 mm), so that the speckle is left
to the discriminator. It can be strong (``lambda_pair = 10``) only because the pairs show the same anatomy; with a
wrong geometry it teaches the wrong brightness. ``lambda_pair = 0`` is plain unpaired CUT.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .networks import NLayerDiscriminator, PatchSampleMLP, ResnetGenerator

NCE_LAYERS = (0, 4, 8, 12, 16)


class PatchNCELoss(nn.Module):
    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.tau = temperature
        self.ce = nn.CrossEntropyLoss()

    def forward(self, q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        k = k.detach()
        pos = (q * k).sum(1, keepdim=True)            # (N, 1)
        neg = q @ k.t()                               # (N, N)
        neg.fill_diagonal_(-1e9)                      # exclude the positive pair
        logits = torch.cat([pos, neg], dim=1) / self.tau
        return self.ce(logits, torch.zeros(len(q), dtype=torch.long, device=q.device))


class CUTModel(nn.Module):
    """G (translator), D (PatchGAN) and F (PatchNCE projector) plus their losses."""

    def __init__(self, ngf: int = 64, ndf: int = 64, n_blocks: int = 9, nce_dim: int = 256,
                 lambda_nce: float = 1.0, lambda_gan: float = 1.0, nce_idt: bool = True,
                 num_patches: int = 256):
        super().__init__()
        self.G = ResnetGenerator(1, 1, ngf, n_blocks)
        self.D = NLayerDiscriminator(1, ndf)
        self.F = PatchSampleMLP(nce_dim)
        self.nce = PatchNCELoss()
        self.lambda_nce, self.lambda_gan, self.nce_idt = lambda_nce, lambda_gan, nce_idt
        self.num_patches = num_patches

    def d_loss(self, real: torch.Tensor, fake: torch.Tensor) -> torch.Tensor:
        """LSGAN discriminator loss."""
        pf, pr = self.D(fake.detach()), self.D(real)
        return 0.5 * (F.mse_loss(pf, torch.zeros_like(pf)) + F.mse_loss(pr, torch.ones_like(pr)))

    def patchnce(self, fs: list[torch.Tensor], gen: torch.Tensor) -> torch.Tensor:
        """``fs``: the encoder features of the input, ``gen``: the picture made from it."""
        fg = self.G(gen, NCE_LAYERS, encode_only=True)
        k, ids = self.F(fs, self.num_patches)
        q, _ = self.F(fg, self.num_patches, patch_ids=ids)
        return self.lambda_nce * sum(self.nce(qi, ki) for qi, ki in zip(q, k)) / len(q)

    def g_loss(self, src: torch.Tensor, real: torch.Tensor):
        """Unpaired generator loss. Returns ``(total, fake, parts)``."""
        fake, fs = self.G(src, NCE_LAYERS)
        pred = self.D(fake)
        gan = self.lambda_gan * F.mse_loss(pred, torch.ones_like(pred))
        nce = self.patchnce(fs, fake)
        total, parts = gan + nce, {"gan": float(gan.detach()), "nce": float(nce.detach())}
        if self.nce_idt:                                  # identity PatchNCE on real US
            same, fr = self.G(real, NCE_LAYERS)
            idt = self.patchnce(fr, same)
            total = total + idt
            parts["nce_idt"] = float(idt.detach())
        return total, fake, parts

    @torch.no_grad()
    def materialize(self, src: torch.Tensor) -> None:
        """Build the lazy PatchNCE MLPs (call before creating the optimiser)."""
        fake, fs = self.G(src, NCE_LAYERS)
        self.patchnce(fs, fake)


def paired_l1(fake: torch.Tensor, target: torch.Tensor, blur: int = 1) -> torch.Tensor:
    """L1 to the paired real picture; ``blur > 1`` (odd) averages both first, so that speckle does not count."""
    if blur > 1:
        if blur % 2 == 0:
            raise ValueError("blur must be odd")
        fake = F.avg_pool2d(fake, blur, stride=1, padding=blur // 2)
        target = F.avg_pool2d(target, blur, stride=1, padding=blur // 2)
    return F.l1_loss(fake, target)
