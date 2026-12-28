"""Pictures on the US display grid, made ready to look at."""
from __future__ import annotations

import numpy as np


def crop_box(support: np.ndarray, pad: int = 4) -> tuple[slice, slice]:
    """The part of the display that holds the fan."""
    rows, cols = np.flatnonzero(support.any(1)), np.flatnonzero(support.any(0))
    return slice(max(rows[0] - pad, 0), rows[-1] + pad + 1), slice(max(cols[0] - pad, 0), cols[-1] + pad + 1)


def stretch(img: np.ndarray, support: np.ndarray, hi: float = 99.5) -> np.ndarray:
    """Contrast for display only: the ``hi`` percentile becomes white (US frames are dark as recorded)."""
    return np.clip(img / max(np.percentile(img[support], hi), 1e-6), 0, 1) * support


def log_view(x: np.ndarray, support: np.ndarray, floor_db: float = 40.0) -> np.ndarray:
    """An amplitude on a dB scale, as the B-mode shows it."""
    db = 20 * np.log10(np.abs(x) + 1e-6)
    db -= np.percentile(db[support], 99.5)
    return np.clip((db + floor_db) / floor_db, 0, 1) * support


def smooth_mask(mask: np.ndarray, sigma: float = 4.0) -> np.ndarray:
    """A projected label without the staircase of its voxels."""
    from scipy.ndimage import gaussian_filter

    return gaussian_filter(np.asarray(mask, float), sigma) > 0.5


def overlay(img: np.ndarray, mask: np.ndarray, color: str, alpha: float = 0.25) -> np.ndarray:
    """A grey picture as RGB with ``mask`` tinted in ``color``."""
    from matplotlib.colors import to_rgb

    rgb = np.repeat(img[..., None], 3, axis=2)
    rgb[mask] = (1 - alpha) * rgb[mask] + alpha * np.asarray(to_rgb(color))
    return rgb
