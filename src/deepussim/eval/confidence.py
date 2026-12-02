"""US confidence maps (Karamalis et al., MedIA 2012) and the deep-field physics-realism score.

The random-walk confidence of a pixel is the probability that a walker starting there reaches
the transducer (top row of the fan) before the absorbing bottom row. It is high in the
well-transmitted near field and low in shadows / deep attenuated regions.

Uses in this project:

* **mask cleaning** -- projected organ labels are cropped where confidence < 0.05, i.e. where
  the US shows nothing reliable;
* **physics realism** -- real US darkens with depth, so its *deep-field confidence* is low. A
  renderer that does not model attenuation/shadowing keeps it high. The AUC of real-vs-generated
  deep-field confidence (0.5 = indistinguishable) is a cheap, US-specific realism score that
  tracked the downstream segmentation result.

Lattice: 8-connected over fan pixels; weights ``w_ij = exp(-beta (|c_i - c_j| + p_ij))`` with a
depth-attenuated intensity ``c = g * exp(-alpha * depth)`` and a small horizontal/diagonal
penalty ``gamma``. Solved on a downsampled grid (``max_rows``) and upsampled.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve


def norm01_robust(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    lo, hi = np.nanpercentile(x, [1, 99])
    return np.clip((x - lo) / max(hi - lo, 1e-6), 0.0, 1.0)


def confidence_map(img: np.ndarray, *, alpha: float = 1.0, beta: float = 10.0,
                   gamma: float = 0.05, max_rows: int = 160, presmooth: float = 2.0) -> np.ndarray:
    """Random-walk confidence of one US frame, in ``[0, 1]``, same shape as ``img``."""
    full = norm01_robust(img)
    H, W = full.shape
    scale = min(1.0, max_rows / H)
    g = ndimage.zoom(full, scale, order=1) if scale < 1.0 else full.copy()
    if presmooth > 0:                      # suppress speckle, else the exp weights underflow
        g = ndimage.gaussian_filter(g, presmooth)
    h, w = g.shape

    content = ndimage.binary_erosion(g > 0.02, iterations=1)
    if content.sum() < 16:
        return np.ones_like(full)

    depth = np.zeros_like(g)                # 0 at the top of each column, 1 at its bottom
    top, bot = np.full(w, -1), np.full(w, -1)
    for c in range(w):
        rows = np.flatnonzero(content[:, c])
        if len(rows):
            top[c], bot[c] = rows[0], rows[-1]
            depth[rows, c] = (rows - top[c]) / max(bot[c] - top[c], 1)
    ci = g * np.exp(-alpha * depth)

    idx = -np.ones((h, w), dtype=int)
    idx[content] = np.arange(int(content.sum()))
    N = int(content.sum())

    rr, cc, grad, pen = [], [], [], []
    for (dr, dc), p in [((0, 1), gamma), ((1, 0), 0.0), ((1, 1), np.sqrt(2) * gamma),
                        ((1, -1), np.sqrt(2) * gamma)]:
        r0, r1, c0, c1 = max(0, -dr), h - max(0, dr), max(0, -dc), w - max(0, dc)
        nb = np.zeros_like(content)
        nb[r0:r1, c0:c1] = content[r0 + dr:r1 + dr, c0 + dc:c1 + dc]
        both = content & nb
        shifted = np.zeros((h, w), dtype=int)
        shifted[r0:r1, c0:c1] = idx[r0 + dr:r1 + dr, c0 + dc:c1 + dc]
        rr.append(idx[both])
        cc.append(shifted[both])
        grad.append(np.abs(ci[both] - np.roll(np.roll(ci, -dr, 0), -dc, 1)[both]))
        pen.append(np.full(int(both.sum()), p))
    ii, jj = np.concatenate(rr), np.concatenate(cc)
    gd, pn = np.concatenate(grad), np.concatenate(pen)
    wij = np.exp(-beta * (gd / max(gd.max(), 1e-6) + pn)) + 1e-6

    Wm = csr_matrix((np.concatenate([wij, wij]), (np.concatenate([ii, jj]), np.concatenate([jj, ii]))),
                    shape=(N, N))
    L = csr_matrix((np.asarray(Wm.sum(1)).ravel(), (np.arange(N), np.arange(N))), shape=(N, N)) - Wm

    seeds = np.full(N, np.nan)              # top of each column = 1 (transducer), bottom = 0
    for c in range(w):
        if top[c] >= 0:
            seeds[idx[top[c], c]] = 1.0
            seeds[idx[bot[c], c]] = 0.0
    marked = ~np.isnan(seeds)
    unk = ~marked
    Lu = L[unk][:, unk]
    nu = Lu.shape[0]
    Lu = Lu + csr_matrix((np.full(nu, 1e-6), (np.arange(nu), np.arange(nu))), shape=(nu, nu))
    xu = spsolve(Lu.tocsc(), -L[unk][:, marked] @ seeds[marked])

    x = np.zeros(N)
    x[marked], x[unk] = seeds[marked], np.clip(xu, 0.0, 1.0)
    conf = np.zeros((h, w))
    conf[content] = x
    if scale < 1.0:
        conf = ndimage.zoom(conf, (H / h, W / w), order=1)[:H, :W]
        if conf.shape != full.shape:
            pad = np.zeros_like(full)
            pad[:conf.shape[0], :conf.shape[1]] = conf
            conf = pad
    return np.clip(conf, 0.0, 1.0)


def frame_confidence_scores(img: np.ndarray) -> tuple[float, float]:
    """``(mean fan confidence, mean deep-half fan confidence)`` of one frame."""
    conf = confidence_map(img)
    fan = norm01_robust(img) > 0.02
    if fan.sum() < 100:
        return float("nan"), float("nan")
    rows = np.flatnonzero(fan.any(1))
    deep = fan.copy()
    deep[:(rows[0] + rows[-1]) // 2] = False
    return float(conf[fan].mean()), float(conf[deep].mean() if deep.any() else conf[fan].mean())


def separation_auc(a: np.ndarray, b: np.ndarray) -> float:
    """Rank AUC between two score samples, reported symmetrically as ``max(auc, 1 - auc)``.

    0.5 = indistinguishable (realistic); 1.0 = perfectly separable.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    if len(a) == 0 or len(b) == 0:
        return 0.5
    ranks = np.argsort(np.argsort(np.concatenate([a, b])))
    auc = (ranks[:len(a)].sum() - len(a) * (len(a) - 1) / 2) / (len(a) * len(b))
    return float(max(auc, 1 - auc))
