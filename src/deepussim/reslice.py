"""Reslice a CBCT (or label) volume along the US imaging plane of a probe pose.

Probe frame: origin at the transducer-face centre, ``+x`` lateral, ``+y`` elevation (the
image is the ``y = 0`` plane), ``+z`` axial into the tissue. Scan lines fan out from a virtual
apex at ``z = -radius_mm``.

Two sampling layouts share one core (probe-frame points -> ``T_cbct_from_probe`` -> voxel ->
``map_coordinates``):

* :func:`reslice_polar` -- the ``(n_ax, n_lat)`` *polar* grid (rows = depth along the beam,
  columns = scan lines). Used for LC2 scoring against an unwrapped US frame.
* :func:`render_on_us_grid` -- the real US *display* grid (e.g. 660 x 880 px) described by a
  fitted :class:`~deepussim.calib.fan.UsFan`. Output is pixel-aligned with the real B-mode
  frame by construction -- no cropping, no resizing.

Use ``order=1`` (trilinear) for intensity and ``order=0`` (nearest) for label volumes so
class ids are never blended.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.ndimage import map_coordinates

from .data.volume import Volume

if TYPE_CHECKING:  # pragma: no cover
    from .calib.fan import UsFan


@dataclass
class ProbeGeometry:
    """Convex-probe fan on a polar grid."""

    radius_mm: float = 64.7   # virtual apex -> transducer face
    fov_deg: float = 57.1     # full sector angle
    depth_mm: float = 93.2    # imaging depth along each beam
    n_lat: int = 256          # scan lines (image width)
    n_ax: int = 512           # samples per scan line (image height)

    def axial_depths_mm(self) -> np.ndarray:
        return np.linspace(0.0, self.depth_mm, self.n_ax)

    def plane_grid(self) -> np.ndarray:
        """Homogeneous probe-frame coordinates of every polar pixel, ``(4, n_ax*n_lat)``."""
        thetas = np.deg2rad(np.linspace(-self.fov_deg / 2.0, self.fov_deg / 2.0, self.n_lat))
        s = self.radius_mm + self.axial_depths_mm()
        ss, th = np.meshgrid(s, thetas, indexing="ij")
        x = ss * np.sin(th)
        z = ss * np.cos(th) - self.radius_mm
        return np.stack([x.ravel(), np.zeros(x.size), z.ravel(), np.ones(x.size)])


def _sample(volume: Volume, pts_probe: np.ndarray, T_cbct_from_probe: np.ndarray,
            order: int, cval: float | None) -> tuple[np.ndarray, np.ndarray]:
    """Sample ``volume`` at homogeneous probe-frame points. Returns ``(values, inside)``."""
    vox = np.linalg.inv(volume.affine) @ (np.asarray(T_cbct_from_probe, float) @ pts_probe)
    inside = np.ones(vox.shape[1], dtype=bool)
    for axis, size in enumerate(volume.shape):
        inside &= (vox[axis] >= 0.0) & (vox[axis] <= size - 1)
    cval = float(np.min(volume.data)) if cval is None else float(cval)
    values = map_coordinates(volume.data, vox[:3], order=order, mode="constant", cval=cval)
    return values, inside


def reslice_polar(volume: Volume, T_cbct_from_probe: np.ndarray, geom: ProbeGeometry,
                  order: int = 1, cval: float | None = None) -> np.ndarray:
    """Sample the fan on the polar grid; returns ``(n_ax, n_lat)``.

    Out-of-volume samples take ``cval`` (default: the volume minimum, i.e. air).
    """
    values, _ = _sample(volume, geom.plane_grid(), T_cbct_from_probe, order, cval)
    return values.reshape(geom.n_ax, geom.n_lat)


def fraction_inside(polar_image: np.ndarray, floor: float | None = None) -> float:
    """Share of fan pixels above the out-of-volume floor -- the tissue-coverage guard."""
    img = np.asarray(polar_image, dtype=float)
    floor = float(np.min(img)) if floor is None else floor
    return float((img > floor + 1e-6).mean())


def render_on_us_grid(volume: Volume, T_cbct_from_probe: np.ndarray, fan: UsFan, *,
                      order: int = 1, fill: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Sample ``volume`` directly onto the real US display grid.

    Returns ``(image, valid)`` with ``image.shape == fan.shape``; ``valid`` marks pixels that
    are inside both the fan sector and the volume. Everything else is set to ``fill``.
    """
    values, inside = _sample(volume, fan.pixel_grid_probe_mm(), T_cbct_from_probe, order, None)
    valid = inside & fan.support_mask().ravel()
    return np.where(valid, values, float(fill)).reshape(fan.shape), valid.reshape(fan.shape)


def grey(values: np.ndarray, window: tuple[float, float]) -> np.ndarray:
    """Volume values as grey levels in ``[0, 1]`` (float32): one window for every cut."""
    lo, hi = window
    return np.clip((np.asarray(values, np.float32) - lo) / (hi - lo), 0.0, 1.0)


def cbct_on_us_grid(volume: Volume, T_cbct_from_probe: np.ndarray, fan: UsFan) -> np.ndarray:
    """The CBCT cut on the US display grid in ``[0, 1]`` -- the renderer input.

    Every cut is shown in the same grey window (:attr:`Volume.window`), so an organ keeps its brightness from
    picture to picture; outside the fan and outside the volume the cut is black.
    """
    img, valid = render_on_us_grid(volume, T_cbct_from_probe, fan, order=1, fill=-np.inf)
    return np.where(valid, grey(np.where(valid, img, 0.0), volume.window), 0.0).astype(np.float32)


def labels_on_us_grid(labels: Volume, T_cbct_from_probe: np.ndarray, fan: UsFan) -> np.ndarray:
    """Integer label map on the US display grid (nearest neighbour, background 0)."""
    lab, _ = render_on_us_grid(labels, T_cbct_from_probe, fan, order=0, fill=0.0)
    return np.rint(lab).astype(np.int16)
