"""Physics-based B-mode model: CBCT cut -> US-like image.

A deliberately simple, interpretable acoustic model. It runs down every scan line of the fan
(:func:`~deepussim.calib.fan.unwrap_fan`), and the result is scan-converted to the display:

0. **coupling** -- the farther the probe face hovers above the skin, the darker the line;
1. **interface reflection** -- amplitude reflectivity ``|dZ| / (Z_i + Z_i+1)`` along depth;
2. **tissue echo** -- how strongly tissue of a grey value scatters back, *measured* (see below);
3. **attenuation + TGC** -- round-trip ``2 * alpha * f * depth`` dB, partly compensated;
4. **acoustic shadowing** -- cumulative transmission down each scan line, so strong
   reflectors cast shadows;
5. **speckle** -- the interference pattern of many small scatterers, with the grain of the real pictures;
6. **log compression** into a dynamic-range window -> ``[0, 1]``.

The echo is what a CBCT cannot supply. It is tempting to let denser tissue echo more, but in our phantom the tubes, some
denser and some less dense than the tissue around them, are all dark in ultrasound: that guess draws half of the anatomy as
a negative. ``scripts/measure_echoes.py`` measures the relation, the darkening with depth and the coupling on paired
frames. The numbers below come from 40 frames of each of the ten training sweeps. Two halves of these sweeps agree within
2 dB for most grey values (3 dB at worst), and the five held-out sweeps show the same curve.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import binary_erosion, gaussian_filter1d

from ..calib.fan import UsFan, unwrap_fan, wrap_fan

#: measured on our phantom: CBCT grey value (reslice.grey) -> echo in dB, 0 for the brightest tissue
ECHO_DB = ((0.15, 0.30, 0.36, 0.42, 0.48, 0.53, 0.58, 0.63, 0.68, 0.75, 0.90),
           (-8.4, -5.8, -2.4, 0.0, -0.1, -1.9, -3.2, -5.2, -6.6, -7.5, -8.7))

#: air gap between probe face and skin (mm) -> loss in dB
COUPLING_DB = ((0.0, 2.0, 4.0, 6.0, 8.0, 11.0, 15.0, 25.0), (0.0, -0.5, -1.6, -3.5, -5.1, -6.8, -8.2, -7.7))


@dataclass(frozen=True)
class PhysicsParams:
    freq_mhz: float = 5.0
    atten_db_cm_mhz: float = 0.5
    tgc_db_cm: float = 2.85         # the scanner's own compensation; with it the picture darkens as the real one does
    echo_db: tuple | None = ECHO_DB  # None: in proportion to the grey value (denser = brighter)
    reflect_scale: float = 3.0      # echo of an interface relative to the tissue
    shadow_scale: float = 1.0       # cumulative-transmission shadowing; 0 disables
    speckle_db: float = 1.9         # spread of the speckle; the scanner has already averaged most of it away
    grain_px: tuple = (1.7, 3.0)    # its grain, along and across the scan lines
    coupling_db: tuple | None = COUPLING_DB  # None: every line touches
    gain_db: float = -32.6          # the brightest tissue at the probe face, relative to white
    dynamic_range_db: float = 50.0
    seed: int | None = 0


def speckle(shape: tuple[int, int], grain_px: tuple, seed: int | None) -> np.ndarray:
    """A speckle pattern in dB with mean 0 and spread 1: the power of filtered complex noise, compounded."""
    rng, power = np.random.default_rng(seed), 0.0
    for _ in range(4):                                                   # looks, as a compounding scanner takes them
        for _ in range(2):
            field = rng.standard_normal(shape, dtype=np.float32)
            for axis, sigma in enumerate(grain_px):
                if sigma > 0:
                    field = gaussian_filter1d(field, sigma, axis=axis, mode="wrap")
            power = power + field * field
    db = 10.0 * np.log10(power + 1e-12)
    return (db - db.mean()) / (db.std() + 1e-12)


def bmode_stages(grey: np.ndarray, depth_mm: np.ndarray, params: PhysicsParams | None = None,
                 gap_mm: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Every intermediate of :func:`bmode`, keyed by step (all ``(depth, line)`` arrays).

    ``reflection`` (1), ``backscatter`` (2), ``attenuation`` (3, per pixel), ``shadow`` (4),
    ``envelope`` = (reflection + backscatter) x attenuation x shadow, ``speckled`` (5) and the
    final ``bmode`` (6) in ``[0, 1]``.
    """
    p = params or PhysicsParams()
    img = np.asarray(grey, dtype=float)
    tissue = img > 0.02                                                  # the rest is air, or outside the CBCT
    inner = binary_erosion(tissue, iterations=2, border_value=1)         # its border is no interface

    Z = img + 1e-3                                                       # impedance proxy
    refl = np.zeros_like(Z)
    refl[1:] = np.abs(Z[1:] - Z[:-1]) / (Z[1:] + Z[:-1])
    refl *= inner                                                        # (1) reflection
    echo = img if p.echo_db is None else 10.0 ** (np.interp(img, *p.echo_db) / 20.0)
    scatter = echo * inner                                               # (2) tissue echo

    depth_cm = np.asarray(depth_mm, dtype=float) / 10.0                  # (3) attenuation / TGC
    atten_db = 2.0 * p.atten_db_cm_mhz * p.freq_mhz * depth_cm - p.tgc_db_cm * depth_cm
    atten = np.broadcast_to(10.0 ** (-atten_db / 20.0)[:, None], refl.shape)

    trans = np.cumprod(np.clip(1.0 - p.shadow_scale * refl ** 2, 0.0, 1.0), axis=0)
    above = np.ones_like(trans)                                          # (4) shadowing: transmission ABOVE a pixel,
    above[1:] = trans[:-1]
    shadow = above ** 2                                                  #     down and back
    refl = refl * p.reflect_scale
    env = (refl + scatter) * atten * shadow
    if gap_mm is not None and p.coupling_db is not None:                 # (0) coupling
        env = env * 10.0 ** (np.interp(gap_mm, *p.coupling_db) / 20.0)

    speckled = env                                                       # (5) speckle
    if p.speckle_db > 0:
        speckled = env * 10.0 ** (p.speckle_db * speckle(env.shape, p.grain_px, p.seed) / 20.0)

    # (6) log compression. The reference is fixed: relative to the brightest pixel of each picture, one bright
    # interface would darken everything else.
    db = 20.0 * np.log10(speckled + 1e-6) + p.gain_db
    out = np.clip(1.0 + db / p.dynamic_range_db, 0.0, 1.0) * tissue
    return {"reflection": refl, "backscatter": scatter, "attenuation": atten, "shadow": shadow, "envelope": env,
            "speckled": speckled, "bmode": out}


def bmode(grey: np.ndarray, depth_mm: np.ndarray, params: PhysicsParams | None = None,
          gap_mm: np.ndarray | None = None) -> np.ndarray:
    """B-mode image in ``[0, 1]`` from a ``(depth, line)`` cut in grey values (:func:`deepussim.reslice.grey`).

    ``depth_mm`` is the depth of every row, ``gap_mm`` the air gap of every line (:func:`gap_under_probe`).
    """
    return bmode_stages(grey, depth_mm, params, gap_mm)["bmode"]


def gap_under_probe(grey: np.ndarray, depth_mm: np.ndarray, skin: float = 0.25) -> np.ndarray:
    """Distance between the probe face and the first tissue of every scan line, mm (``inf``: no tissue at all)."""
    body = np.asarray(grey) > skin
    return np.where(body.any(axis=0), np.asarray(depth_mm)[body.argmax(axis=0)], np.inf)


def couple_to_skin(grey: np.ndarray, depth_mm: np.ndarray, below_mm: float = 3.0) -> np.ndarray:
    """Fill the air between the probe face and the skin with the tissue ``below_mm`` under the skin, line by line.

    A real probe indents the tissue and is acoustically coupled (gel), but a rigid CBCT slice keeps an air gap under the
    edges of the curved face. Left as air, the skin becomes a near-total reflector whose shadow stripes every scan line;
    filled, the beam enters the tissue directly.
    """
    img = np.array(grey, dtype=float, copy=True)
    depth = np.asarray(depth_mm)
    gap = gap_under_probe(img, depth)
    start = np.searchsorted(depth, gap + below_mm)
    for line in np.flatnonzero(np.isfinite(gap) & (start < len(depth))):
        img[: start[line], line] = img[start[line], line]
    return img


def _lines(cut: np.ndarray, fan: UsFan, params: PhysicsParams | None, n_ax: int, n_lat: int) -> tuple:
    depth = np.linspace(0.0, fan.depth_mm, n_ax)
    lines = unwrap_fan(cut, fan, n_ax, n_lat)
    return couple_to_skin(lines, depth), depth, params, gap_under_probe(lines, depth)


def display_stages(cut: np.ndarray, fan: UsFan, params: PhysicsParams | None = None, n_ax: int = 512,
                   n_lat: int = 384) -> dict[str, np.ndarray]:
    """:func:`bmode_stages` of a cut on the US display grid, every stage scan-converted back to that grid."""
    return {name: wrap_fan(stage, fan) for name, stage in bmode_stages(*_lines(cut, fan, params, n_ax, n_lat)).items()}


def render_display(cut: np.ndarray, fan: UsFan, params: PhysicsParams | None = None, n_ax: int = 512,
                   n_lat: int = 384) -> np.ndarray:
    """Physics render of a CBCT cut (:func:`deepussim.reslice.cbct_on_us_grid`) on the same US display grid."""
    return wrap_fan(bmode(*_lines(cut, fan, params, n_ax, n_lat)), fan)
