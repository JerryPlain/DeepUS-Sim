"""Downstream benchmark: binary liver segmentation with a frozen SAM2 encoder + small head.

The question it answers: *does adding generated US to a limited real training set help on
held-out real US?* (train-on-synthetic-and-real, test-on-real). The SAM2 Hiera image encoder
is frozen; only a light conv decoder is trained, so the result reflects the data, not a big
fine-tune.

Dataset layout (``scripts/build_liver_dataset.py``)::

    <root>/<split>/images.npy   (N, 660, 880) uint8
    <root>/<split>/masks.npy    (N, 660, 880) uint8 {0, 1}
    <root>/<split>/meta.csv     sequence, frame, is_positive, organ_cov, conf_in_organ, decision

Requires ``torch`` and ``sam2`` (``pip install git+https://github.com/facebookresearch/sam2``).
"""
from __future__ import annotations

import copy
import csv
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

IMG_SIZE = 1024          # SAM2 encoder input
LOSS_RES = 256           # decoder output / loss resolution
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def preprocess(images: torch.Tensor) -> torch.Tensor:
    """``(N, H, W)`` uint8/float US -> normalised ``(N, 3, 1024, 1024)`` SAM2 input."""
    x = images.float()
    if images.dtype == torch.uint8 or x.max() > 1.5:
        x = x / 255.0
    x = F.interpolate(x[:, None], size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
    return (x.repeat(1, 3, 1, 1) - IMAGENET_MEAN) / IMAGENET_STD


class LiverSet:
    """One split: the frames and their masks, and every frame once through the frozen encoder."""

    def __init__(self, root: Path, split: str, indices=None):
        root = Path(root)
        meta = list(csv.DictReader((root / split / "meta.csv").open()))
        idx = np.arange(len(meta)) if indices is None else np.asarray(indices)
        images, masks = (np.load(root / split / f, mmap_mode="r") for f in ("images.npy", "masks.npy"))
        self.images, self.masks = (np.stack([x[i] for i in idx]) for x in (images, masks))
        self.meta = [meta[i] for i in idx]
        self.features = self.low = None

    def __len__(self) -> int:
        return len(self.images)

    def encode(self, embed, device: str, batch: int = 8) -> LiverSet:
        """The features (the encoder is frozen, so once is enough) and the masks at the resolution of the loss."""
        self.features = encode(embed, self.images, device, batch)
        self.low = F.interpolate(torch.from_numpy(self.masks.astype(np.float32))[:, None], size=(LOSS_RES, LOSS_RES),
                                 mode="nearest").to(device)
        return self


def limited_indices(root: Path, n_pos: int, n_neg: int, seed: int, val_sweeps: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """A small real training set and the frames that watch over it, both from the train split.

    The seed sets ``val_sweeps`` whole sweeps aside; from the others it draws ``n_pos`` frames with the liver and
    ``n_neg`` without.
    """
    meta = list(csv.DictReader((Path(root) / "train" / "meta.csv").open()))
    sweep, positive = np.array([r["sequence"] for r in meta]), np.array([int(r["is_positive"]) == 1 for r in meta])
    rng = np.random.default_rng(seed)
    aside = np.isin(sweep, rng.permutation(np.unique(sweep[positive]))[:val_sweeps])
    pos, neg = (rng.permutation(np.flatnonzero(which & ~aside)) for which in (positive, ~positive))
    return np.concatenate([pos[:n_pos], neg[:n_neg]]), np.flatnonzero(aside)


class SegHead(nn.Module):
    """SAM2 ``vision_features`` (256 x 64 x 64) -> 1-channel logits at ``LOSS_RES``."""

    def __init__(self, in_ch: int = 256):
        super().__init__()

        def block(ci, co):
            return nn.Sequential(nn.Conv2d(ci, co, 3, padding=1), nn.GroupNorm(8, co), nn.GELU())

        self.dec = nn.ModuleList([block(in_ch, 128), block(128, 64), block(64, 32)])
        self.out = nn.Conv2d(32, 1, 1)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        x = feat
        for blk in self.dec:
            x = blk(F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False))
        x = F.interpolate(x, size=(LOSS_RES, LOSS_RES), mode="bilinear", align_corners=False)
        return self.out(x)


def load_sam2_encoder(cfg: str, ckpt: str, device: str):
    """Frozen SAM2 image encoder as a callable ``x -> (B, 256, 64, 64)``."""
    from sam2.build_sam import build_sam2

    encoder = build_sam2(cfg, ckpt, device=device, mode="eval").image_encoder.eval()
    for p in encoder.parameters():
        p.requires_grad_(False)

    def embed(x: torch.Tensor) -> torch.Tensor:
        out = encoder(x)
        return out["vision_features"] if isinstance(out, dict) else out

    return embed


def dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    p = torch.sigmoid(logits)
    inter = (p * target).sum((1, 2, 3))
    return (1 - (2 * inter + eps) / (p.sum((1, 2, 3)) + target.sum((1, 2, 3)) + eps)).mean()


def train_head(features: torch.Tensor, low: torch.Tensor, steps: int, batch: int = 8, lr: float = 1e-3,
               score=None, every: int = 50) -> tuple[SegHead, SegHead]:
    """Train a new head on encoded frames: BCE + soft Dice, the learning rate falls to zero along a cosine.

    Returns the best state and the last one. ``score(step, mean loss, head)`` is called every ``every`` steps, and the
    best state is the one with the highest value: on a few frames a head soon learns them by heart. Judge it on frames
    that are neither trained on nor tested on. Without ``score`` both are the last state.
    """
    head = SegHead(features.shape[1]).to(features.device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    rate = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / (0.05 * steps)) * 0.5 * (1 + math.cos(math.pi * s / steps)))
    order, at, total, best, kept = torch.randperm(len(features)), 0, 0.0, -math.inf, None
    for step in range(1, steps + 1):
        if at + batch > len(order):
            order, at = torch.randperm(len(features)), 0
        pick = order[at: at + batch].to(features.device)
        at += batch
        head.train()
        with torch.autocast(features.device.type, torch.bfloat16, enabled=features.is_cuda):
            logit = head(features[pick])
        logit = logit.float()
        loss = F.binary_cross_entropy_with_logits(logit, low[pick]) + dice_loss(logit, low[pick])
        opt.zero_grad()
        loss.backward()
        opt.step()
        rate.step()
        total += float(loss.detach())
        if step % every == 0:
            head.eval()
            now = -math.inf if score is None else score(step, total / every, head)
            if now > best:
                best, kept = now, copy.deepcopy(head.state_dict())
            total = 0.0
    best_head = copy.deepcopy(head)
    if kept is not None:
        best_head.load_state_dict(kept)
    return best_head.eval(), head.eval()


@torch.no_grad()
def predict(head: SegHead, features: torch.Tensor, out_shape, batch: int = 16) -> np.ndarray:
    """Boolean masks at full resolution, ``(N, H, W)``."""
    out = [F.interpolate(head(f), size=out_shape, mode="bilinear", align_corners=False)[:, 0] > 0
           for f in features.split(batch)]
    return torch.cat(out).cpu().numpy()


@torch.no_grad()
def encode(embed, images: np.ndarray, device: str, batch: int = 8) -> torch.Tensor:
    """SAM2 ``vision_features`` of every image, ``(N, 256, 64, 64)``."""
    return torch.cat([embed(preprocess(torch.from_numpy(np.asarray(images[s:s + batch]))).to(device)).float()
                      for s in range(0, len(images), batch)])


@torch.no_grad()
def encode_pooled(embed, images: np.ndarray, device: str, batch: int = 8) -> np.ndarray:
    """Globally pooled SAM2 features ``(N, 256)`` -- the feature space of the C2ST."""
    return np.concatenate([encode(embed, images[s:s + batch], device, batch).mean((2, 3)).cpu().numpy()
                           for s in range(0, len(images), batch)])
