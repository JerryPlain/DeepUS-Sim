"""Seat the probe on the skin: the depth constraint the robot data gives for free.

Every in-contact frame was recorded with the transducer face *touching the skin*. Mapped into
the CBCT through the measured placement, the faces should therefore lie on the body surface. The
measured placement violates this by ~10 cm (the faces land deep inside the body), an offset far
beyond the +-15 mm LC2 search range. :func:`seat_offset_mm` measures, for every contact frame, how
far the CBCT skin lies behind the face along the beam, and returns the single translation (CBCT
mm, along the mean beam) that moves the faces onto the skin. It is folded into the placement
(``calib.rig.SKIN_SEAT_MM``) before LC2 refines the remaining residual.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import map_coordinates

from ..data.volume import Volume


def skin_threshold(volume: Volume) -> float:
    """Midway between air (the volume minimum) and typical tissue (median of non-air voxels)."""
    air = float(volume.data.min())
    tissue = float(np.median(volume.data[volume.data > air + 1e-3]))
    return 0.5 * (air + tissue)


def skin_depths(volume: Volume, poses_cbct_mm: np.ndarray, threshold: float | None = None,
                max_mm: float = 200.0, step_mm: float = 0.5) -> np.ndarray:
    """Signed distance (mm) from each probe face to the skin, measured against the beam.

    Positive: the face is inside the body by that much; negative: the face hovers above the
    skin. NaN when no air/tissue transition is found within ``max_mm``.
    """
    thr = skin_threshold(volume) if threshold is None else threshold
    s = np.arange(0.0, max_mm, step_mm)
    inv = np.linalg.inv(volume.affine)
    out = np.full(len(poses_cbct_mm), np.nan)
    for i, T in enumerate(np.asarray(poses_cbct_mm, float)):
        p, ax = T[:3, 3], T[:3, 2] / np.linalg.norm(T[:3, 2])
        back = p[None] - s[:, None] * ax[None]                  # face -> outside, against the beam
        fwd = p[None] + s[:, None] * ax[None]                   # face -> into the body
        v_back = map_coordinates(volume.data, (back @ inv[:3, :3].T + inv[:3, 3]).T, order=1,
                                 cval=float(volume.data.min()))
        if v_back[0] >= thr:                                     # face in tissue: find the skin behind it
            air = np.flatnonzero(v_back < thr)
            out[i] = s[air[0]] if air.size else np.nan
        else:                                                    # face in air: find the skin ahead of it
            v_fwd = map_coordinates(volume.data, (fwd @ inv[:3, :3].T + inv[:3, 3]).T, order=1,
                                    cval=float(volume.data.min()))
            tissue = np.flatnonzero(v_fwd >= thr)
            out[i] = -s[tissue[0]] if tissue.size else np.nan
    return out


def seat_offset_mm(volume: Volume, poses_cbct_mm: np.ndarray, press_mm: float = 0.0) -> np.ndarray:
    """CBCT-frame translation (mm) to append to the placement so the faces sit on the skin.

    ``press_mm`` keeps the faces that far inside the skin (probe indentation). With
    ``T_world_from_cbct' = T_world_from_cbct @ translation(offset / 1000)`` every probe pose in
    the CBCT frame moves by ``-offset``, i.e. back along the beam by the median skin depth.
    """
    depth = skin_depths(volume, poses_cbct_mm)
    axial = np.mean([T[:3, 2] / np.linalg.norm(T[:3, 2]) for T in poses_cbct_mm], axis=0)
    axial /= np.linalg.norm(axial)
    return (np.nanmedian(depth) - press_mm) * axial
