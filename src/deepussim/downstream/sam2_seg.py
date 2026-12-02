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

import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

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


class LiverSet(Dataset):
    """US frame -> (SAM2 input, low-res mask for the loss, full-res mask for evaluation)."""

    def __init__(self, root: Path, split: str, indices=None):
        root = Path(root)
        self.images = np.load(root / split / "images.npy")
        self.masks = np.load(root / split / "masks.npy")
        self.meta = list(csv.DictReader((root / split / "meta.csv").open()))
        self.idx = np.arange(len(self.images)) if indices is None else np.asarray(indices)

    def __len__(self) -> int:
        return len(self.idx)

    def __getitem__(self, i: int):
        j = int(self.idx[i])
        img = preprocess(torch.from_numpy(self.images[j])[None])[0]
        m = torch.from_numpy(self.masks[j].astype(np.float32))
        m_low = F.interpolate(m[None, None], size=(LOSS_RES, LOSS_RES), mode="nearest")[0, 0]
        return img, m_low, m, j


def limited_indices(root: Path, n_pos: int, n_neg: int, seed: int) -> np.ndarray:
    """Seeded subset of the train split: ``n_pos`` liver-positive + ``n_neg`` negative frames."""
    meta = list(csv.DictReader((Path(root) / "train" / "meta.csv").open()))
    pos = np.array([i for i, r in enumerate(meta) if int(r["is_positive"]) == 1])
    neg = np.array([i for i, r in enumerate(meta) if int(r["is_positive"]) == 0])
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.permutation(pos)[:n_pos], rng.permutation(neg)[:min(n_neg, len(neg))]])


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


@torch.no_grad()
def predict(embed, head: SegHead, img: torch.Tensor, out_shape) -> torch.Tensor:
    """Binary full-resolution prediction for a batch of preprocessed images."""
    logit = F.interpolate(head(embed(img)), size=out_shape, mode="bilinear", align_corners=False)
    return (torch.sigmoid(logit)[:, 0] > 0.5).float()


@torch.no_grad()
def encode_pooled(embed, images: np.ndarray, device: str, batch: int = 16) -> np.ndarray:
    """Globally pooled SAM2 features ``(N, 256)`` -- the feature space of the C2ST."""
    feats = []
    for s in range(0, len(images), batch):
        x = preprocess(torch.from_numpy(np.asarray(images[s:s + batch])))
        feats.append(embed(x.to(device)).mean((2, 3)).cpu().numpy())
    return np.concatenate(feats)
