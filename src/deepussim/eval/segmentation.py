"""Segmentation metrics: Dice / IoU and the Normalized Surface Dice (NSD @ tau)."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt


def dice_iou(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float]:
    """Dice and IoU of two binary masks (1.0 when both are empty)."""
    p, g = np.asarray(pred, bool), np.asarray(gt, bool)
    inter, s, union = (p & g).sum(), p.sum() + g.sum(), (p | g).sum()
    return (2 * inter / (s + 1e-6) if s else 1.0), (inter / union if union else 1.0)


def _boundary(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, bool)
    return m & ~binary_erosion(m)


def surface_dice(pred: np.ndarray, gt: np.ndarray, tau_px: float) -> float:
    """Share of both boundaries lying within ``tau_px`` of the other boundary.

    Fair to a coarse ground truth whose exact boundary is uncertain (here: a CBCT label
    projected through a ~mm registration), so it is the primary metric; Dice is reported for
    reference.
    """
    sp, sg = _boundary(pred), _boundary(gt)
    n_p, n_g = int(sp.sum()), int(sg.sum())
    if n_p == 0 and n_g == 0:
        return 1.0
    if n_p == 0 or n_g == 0:
        return 0.0
    close_p = int((distance_transform_edt(~sg)[sp] <= tau_px).sum())
    close_g = int((distance_transform_edt(~sp)[sg] <= tau_px).sum())
    return (close_p + close_g) / (n_p + n_g)
