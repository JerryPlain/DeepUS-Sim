"""The convex-probe imaging fan, fitted from real B-mode frames.

A curvilinear B-mode frame is a *sector*: scan lines diverge from a virtual apex above the
transducer face, bounded by two straight side edges, the face arc (radius ``r0``) and the
depth arc (radius ``r1``). Fitting that sector once per probe/depth setting gives

* :class:`UsFan` -- the **display** geometry (apex/radii in pixels + mm/px). It is the single
  source of truth for where the US image lives; CBCT and labels are sampled *directly onto*
  this pixel grid (:func:`deepussim.reslice.render_on_us_grid`), so they are pixel-aligned with
  the US by construction.
* :class:`~deepussim.reslice.ProbeGeometry` -- the equivalent **polar** (depth x scan-line)
  grid used for LC2 scoring (:meth:`UsFan.to_probe_geometry`), together with
  :func:`unwrap_fan`, which resamples a real frame onto that grid.

Display <-> probe mapping (shared apex, shared ``(sin, cos)`` split, so no trigonometry)::

    x_probe = (col - apex_x) * spacing_mm
    z_probe = (row - apex_y) * spacing_mm - radius_mm      # probe origin = face centre

Fit (on a max-envelope over contact frames, which fills the speckle):
1. threshold -> largest connected component -> fill holes;
2. a circle through the arc of the transducer's face, the first bright pixel of every column: its centre is the apex,
   its radius ``r0``. This arc is bright in every picture;
3. ``r1`` along the apex column; ``fov`` from the widest angle at which either side shows tissue.

Do not take the point where the two sides cross for the apex, as the first version did. A scanner may steer its outer
beams outwards, and then they cross somewhere else: 73 px below the true centre on ours, and 55 px beside it when one
side of the probe has no contact. ``configs/us_fan.json`` still comes from that version, because every network and every
number of the repository was made with it; the README says what that costs.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..reslice import ProbeGeometry


@dataclass
class FanFit:
    """Pixel-space sector fit."""

    apex_px: tuple[float, float]   # (x=col, y=row); y < 0 means above the frame
    r0_px: float                   # apex -> face arc
    r1_px: float                   # apex -> depth arc
    fov_deg: float                 # full sector angle
    resid_px: float                # rms distance of the face from the fitted circle


def contact_envelope(images, contact=None) -> np.ndarray:
    """Pixel-wise max over (in-contact) frames: everything ever bright = the fan."""
    imgs = np.asarray(images)
    if contact is not None:
        imgs = imgs[np.asarray(contact, dtype=bool)]
    if imgs.size == 0:
        raise ValueError("no frames to build the envelope from")
    return imgs.max(axis=0)


def fan_mask(image: np.ndarray, threshold: int = 6) -> np.ndarray:
    """Binary sector mask: threshold -> largest connected component -> fill holes."""
    from scipy import ndimage

    m = np.asarray(image) > threshold
    lab, n = ndimage.label(m)
    if n > 1:
        sizes = ndimage.sum(np.ones_like(lab), lab, range(1, n + 1))
        m = lab == int(np.argmax(sizes)) + 1
    return ndimage.binary_fill_holes(m)


def _face_arc(top: np.ndarray, tolerance_px: float = 1.5, trials: int = 3000,
              min_columns: int = 40) -> tuple[float, float, float, float]:
    """``(centre_x, centre_y, radius, rms)`` of the arc that most columns lie on.

    ``top`` holds the first bright pixel ``(x, y)`` of every column. Many are not on the arc: beside the face a column
    starts at the side of the sector, and a dark spot under the skin moves its first bright pixel down. So circles
    through three random columns are tried, the one with the most columns on it wins (the draw is seeded), and least
    squares over those columns gives the numbers. A circle counts only with a fifth of its columns on either side of its
    centre: along one straight side of the sector a very large circle would fit as well.
    """
    if len(top) < min_columns:
        raise ValueError("cannot see the face arc")
    rng = np.random.default_rng(0)
    a, b, c = (top[rng.integers(0, len(top), trials)] for _ in range(3))
    (bx, by), (cx, cy) = (b - a).T, (c - a).T
    det = 2.0 * (bx * cy - by * cx)
    ok = np.abs(det) > 1e-6
    a, bx, by, cx, cy, det = a[ok], bx[ok], by[ok], cx[ok], cy[ok], det[ok]
    bb, cc = bx ** 2 + by ** 2, cx ** 2 + cy ** 2
    ux, uy = (cy * bb - by * cc) / det, (bx * cc - cx * bb) / det
    x0, y0, radius = a[:, 0] + ux, a[:, 1] + uy, np.hypot(ux, uy)
    ok = (radius > 20.0) & (radius < 5000.0) & (y0 < top[:, 1].min())
    x0, y0, radius = x0[ok, None], y0[ok, None], radius[ok, None]
    if len(x0) == 0:
        raise ValueError("cannot see the face arc")
    on = np.abs(np.hypot(top[:, 0] - x0, top[:, 1] - y0) - radius) <= tolerance_px
    left, votes = (on & (top[:, 0] < x0)).sum(axis=1), on.sum(axis=1)
    votes = np.where(np.minimum(left, votes - left) >= 0.2 * votes, votes, 0)
    k = int(np.argmax(votes))
    if votes[k] < min_columns:
        raise ValueError("cannot see the face arc")
    x, y, r = float(x0[k, 0]), float(y0[k, 0]), float(radius[k, 0])
    for _ in range(5):
        p = top[np.abs(np.hypot(top[:, 0] - x, top[:, 1] - y) - r) <= tolerance_px]
        (x, y, q), *_ = np.linalg.lstsq(np.column_stack([2.0 * p, np.ones(len(p))]), (p ** 2).sum(axis=1), rcond=None)
        r = math.sqrt(q + x * x + y * y)
    rms = float(np.sqrt(np.mean((np.hypot(p[:, 0] - x, p[:, 1] - y) - r) ** 2)))
    return float(x), float(y), r, rms


def fit_fan_pixels(image: np.ndarray, threshold: int = 6) -> FanFit:
    """Fit the convex sector of a B-mode envelope in pixel units.

    Centre and face radius are right on a single frame. The far arc and the angle are only as wide as what has lit up,
    so give it the envelope of a sweep (:func:`contact_envelope`).
    """
    m = fan_mask(image, threshold)
    H, W = m.shape
    if np.count_nonzero(m.any(axis=1)) < 10:
        raise ValueError("no fan detected -- check the threshold")
    columns = np.flatnonzero(m.any(axis=0))
    first, last = m[:, columns].argmax(axis=0), H - 1 - m[::-1, columns].argmax(axis=0)
    inside = first > 2                                       # higher up, the frame cuts the arc off
    ax, ay, r0, rms = _face_arc(np.column_stack([columns, first])[inside].astype(float))

    middle = np.abs(columns - ax) < 0.1 * W
    if not middle.any():
        raise ValueError("the middle of the fan is outside the frame -- degenerate fit")
    r1 = float(np.median(np.hypot(columns[middle] - ax, last[middle] - ay)))

    angles = []
    for y in range(H):
        on = np.flatnonzero(m[y])
        if on.size > 10:
            ends = [ax - on[0]] if on[0] > 2 else []         # a row that ends at the frame was cut off by it
            ends += [on[-1] - ax] if on[-1] < W - 3 else []
            angles += [math.atan2(e, y - ay) for e in ends]
    if len(angles) < 10:
        raise ValueError("neither side of the fan is in the frame")
    return FanFit((ax, ay), r0, r1, 2.0 * math.degrees(np.percentile(angles, 98)), rms)


def unwrap_fan(image: np.ndarray, fan: FanFit | UsFan, n_ax: int = 512, n_lat: int = 256,
               order: int = 1) -> np.ndarray:
    """Resample a B-mode frame onto the ``(n_ax, n_lat)`` polar grid of :class:`ProbeGeometry`.

    Rows run along the beam (face -> depth), columns across scan lines (-fov/2 -> +fov/2) --
    the same layout :func:`deepussim.reslice.reslice_polar` produces, so the two can be
    compared pixel-for-pixel by LC2.
    """
    from scipy.ndimage import map_coordinates

    if isinstance(fan, UsFan):
        fan = fan.as_fit()
    ax, ay = fan.apex_px
    theta = np.deg2rad(np.linspace(-fan.fov_deg / 2.0, fan.fov_deg / 2.0, n_lat))
    r = fan.r0_px + np.outer(np.linspace(0.0, 1.0, n_ax), np.ones(n_lat)) * (fan.r1_px - fan.r0_px)
    th = np.outer(np.ones(n_ax), theta)
    px, py = ax + r * np.sin(th), ay + r * np.cos(th)
    out = map_coordinates(np.asarray(image, dtype=float), [py.ravel(), px.ravel()],
                          order=order, mode="constant", cval=0.0)
    return out.reshape(n_ax, n_lat)


def wrap_fan(polar: np.ndarray, fan: UsFan, order: int = 1) -> np.ndarray:
    """Scan conversion, the inverse of :func:`unwrap_fan`: a polar image onto the display, 0 outside the fan."""
    from scipy.ndimage import map_coordinates

    n_ax, n_lat = polar.shape
    r, theta = fan.polar_of_pixels()
    inside = fan.support_mask()
    at = [(r[inside] - fan.r0_px) / (fan.r1_px - fan.r0_px) * (n_ax - 1),
          (theta[inside] / fan.fov_deg + 0.5) * (n_lat - 1)]
    out = np.zeros(fan.shape, dtype=float)
    out[inside] = map_coordinates(np.asarray(polar, dtype=float), at, order=order, mode="nearest")
    return out


@dataclass(frozen=True)
class UsFan:
    """Convex sector of the B-mode display, in pixels, plus the mm/px scale."""

    apex_x_px: float
    apex_y_px: float
    r0_px: float
    r1_px: float
    fov_deg: float
    spacing_mm: float
    rows: int
    cols: int
    resid_px: float = 0.0
    source: str = ""

    # ---- physical quantities ---------------------------------------------------------
    @property
    def radius_mm(self) -> float:
        """Virtual apex -> transducer face."""
        return self.r0_px * self.spacing_mm

    @property
    def depth_mm(self) -> float:
        """Imaging depth along each beam."""
        return (self.r1_px - self.r0_px) * self.spacing_mm

    @property
    def shape(self) -> tuple[int, int]:
        return (self.rows, self.cols)

    def to_probe_geometry(self, n_ax: int = 512, n_lat: int = 256) -> ProbeGeometry:
        """The equivalent polar grid (used by LC2)."""
        return ProbeGeometry(radius_mm=self.radius_mm, fov_deg=self.fov_deg,
                             depth_mm=self.depth_mm, n_lat=n_lat, n_ax=n_ax)

    def as_fit(self) -> FanFit:
        return FanFit((self.apex_x_px, self.apex_y_px), self.r0_px, self.r1_px,
                      self.fov_deg, self.resid_px)

    # ---- display-space geometry (cached per fan + shape; arrays are read-only) ----------
    def polar_of_pixels(self, shape: tuple[int, int] | None = None):
        """``(r_px, theta_deg)`` of every display pixel."""
        return _polar(self, tuple(shape or self.shape))

    def support_mask(self, shape: tuple[int, int] | None = None) -> np.ndarray:
        """Pixels the probe actually images."""
        return _support(self, tuple(shape or self.shape))

    def pixel_grid_probe_mm(self, shape: tuple[int, int] | None = None) -> np.ndarray:
        """Homogeneous probe-frame mm coordinates of every display pixel, ``(4, rows*cols)``."""
        return _grid(self, tuple(shape or self.shape))

    # ---- persistence -----------------------------------------------------------------
    def save(self, path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")
        return path

    @classmethod
    def load(cls, path) -> UsFan:
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))

    @classmethod
    def from_fit(cls, fit: FanFit, spacing_mm: float, shape: tuple[int, int],
                 source: str = "") -> UsFan:
        return cls(apex_x_px=float(fit.apex_px[0]), apex_y_px=float(fit.apex_px[1]),
                   r0_px=float(fit.r0_px), r1_px=float(fit.r1_px), fov_deg=float(fit.fov_deg),
                   spacing_mm=float(spacing_mm), rows=int(shape[0]), cols=int(shape[1]),
                   resid_px=float(fit.resid_px), source=source)

    @classmethod
    def fit(cls, images, contact, spacing_mm: float, source: str = "") -> UsFan:
        """Fit from a sweep's contact-frame envelope."""
        env = contact_envelope(images, contact)
        return cls.from_fit(fit_fan_pixels(env), spacing_mm, env.shape, source=source)


def _readonly(a: np.ndarray) -> np.ndarray:
    a.setflags(write=False)
    return a


@lru_cache(maxsize=8)
def _polar(fan: UsFan, shape: tuple[int, int]):
    rr, cc = np.mgrid[0:shape[0], 0:shape[1]]
    dx, dy = cc - fan.apex_x_px, rr - fan.apex_y_px
    return _readonly(np.hypot(dx, dy)), _readonly(np.degrees(np.arctan2(dx, dy)))


@lru_cache(maxsize=8)
def _support(fan: UsFan, shape: tuple[int, int]) -> np.ndarray:
    r, theta = _polar(fan, shape)
    return _readonly((r >= fan.r0_px) & (r <= fan.r1_px) & (np.abs(theta) <= fan.fov_deg / 2.0))


@lru_cache(maxsize=8)
def _grid(fan: UsFan, shape: tuple[int, int]) -> np.ndarray:
    rr, cc = np.mgrid[0:shape[0], 0:shape[1]]
    x = (cc - fan.apex_x_px) * fan.spacing_mm
    z = (rr - fan.apex_y_px) * fan.spacing_mm - fan.radius_mm
    return _readonly(np.stack([x.ravel(), np.zeros(x.size), z.ravel(), np.ones(x.size)]))


def default_fan_path() -> Path:
    """``configs/us_fan.json`` of the repository (the fitted fan of the 2026-06-12 probe)."""
    return Path(__file__).resolve().parents[3] / "configs" / "us_fan.json"


def load_default_fan() -> UsFan:
    return UsFan.load(default_fan_path())
