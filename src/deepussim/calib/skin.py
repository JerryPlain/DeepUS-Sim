"""Where is the skin? A check of the calibration that the images do not enter.

Every in-contact frame was recorded with the probe face *on the skin*. Mapped into the CBCT, the faces have to
lie on the body surface, give or take the few millimetres that a probe presses in. :func:`skin_depths` measures
how far every face is off, along its beam.

If the faces are far off, ask *why* before moving anything. A constant offset along the beam usually means that
the mount length starts at another frame than the recorded pose does (the bare flange, say, instead of the hand).
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import map_coordinates

from ..data.volume import Volume


def skin_depths(volume: Volume, poses_cbct_mm: np.ndarray, threshold: float | None = None,
                max_mm: float = 200.0, step_mm: float = 0.5) -> np.ndarray:
    """Signed distance (mm) from each probe face to the skin, measured against the beam.

    Positive: the face is inside the body by that much; negative: the face hovers above the
    skin. NaN when no air/tissue transition is found within ``max_mm``.
    """
    thr = volume.skin_level if threshold is None else threshold
    air = float(volume.data.min())
    s = np.arange(0.0, max_mm, step_mm)
    out = np.full(len(poses_cbct_mm), np.nan)
    for i, T in enumerate(np.asarray(poses_cbct_mm, float)):
        p, ax = T[:3, 3], T[:3, 2] / np.linalg.norm(T[:3, 2])

        def along(direction, p=p):
            return map_coordinates(volume.data, volume.mm_to_voxel(p + s[:, None] * direction).T, order=1, cval=air)

        back = along(-ax)                                # face -> outside, against the beam
        if back[0] >= thr:                               # face in tissue: find the skin behind it
            hit = np.flatnonzero(back < thr)
            out[i] = s[hit[0]] if hit.size else np.nan
        else:                                            # face in air: find the skin ahead of it
            hit = np.flatnonzero(along(ax) >= thr)
            out[i] = -s[hit[0]] if hit.size else np.nan
    return out
