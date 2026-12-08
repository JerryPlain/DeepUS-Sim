"""Physics-based B-mode model: CBCT slice (impedance proxy) -> US-like image.

A deliberately simple, interpretable acoustic model, applied along each scan line
(rows = depth, columns = scan lines):

1. **interface reflection** -- amplitude reflectivity ``|dZ| / (Z_i + Z_i+1)`` along depth;
2. **diffuse backscatter** -- homogeneous tissue echoes in proportion to echogenicity;
3. **attenuation + TGC** -- round-trip ``2 * alpha * f * depth`` dB, partly compensated;
4. **acoustic shadowing** -- cumulative transmission down each scan line, so strong
   reflectors cast shadows and the deep field darkens;
5. **speckle** -- multiplicative log-normal texture;
6. **log compression** into a dynamic-range window -> ``[0, 1]``.

Shadowing is what gives the generated US realistic *deep-field* physics; a learned
CBCT -> US translator (CUT) does not invent it. The physics output is also the input of the
*physics-refined* renderer, which only has to add realistic texture.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import binary_erosion, gaussian_filter1d


@dataclass
class PhysicsParams:
    freq_mhz: float = 5.0
    atten_db_cm_mhz: float = 0.5
    tgc_db_cm: float = 0.5
    reflect_scale: float = 1.0
    scatter_scale: float = 0.3      # diffuse backscatter; 0 = interfaces only (near-black image)
    shadow_scale: float = 1.0       # cumulative-transmission shadowing; 0 disables
    beam_width_px: float = 0.0      # lateral beam blur; off: it regressed deep-field realism
    speckle_sigma: float = 0.5
    gain_db: float = 0.0
    dynamic_range_db: float = 50.0
    seed: int | None = 0


def _normalize(x: np.ndarray) -> np.ndarray:
    lo, hi = float(x.min()), float(x.max())
    return (x - lo) / (hi - lo) if hi > lo else np.zeros_like(x)


def bmode_stages(intensity: np.ndarray, depth_mm: np.ndarray, params: PhysicsParams | None = None,
                 mask: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Every intermediate of :func:`bmode`, keyed by step (all ``(depth, lateral)`` arrays).

    ``reflection`` (1), ``backscatter`` (2), ``attenuation`` (3, per pixel), ``shadow`` (4),
    ``envelope`` = (reflection + backscatter) x attenuation x shadow, ``speckled`` (5) and the
    final ``bmode`` (6) in ``[0, 1]``.
    """
    p = params or PhysicsParams()
    img = np.asarray(intensity, dtype=float)
    if mask is None:
        mask = img > float(img.max()) * 0.02
    inner = binary_erosion(mask, iterations=2)

    Z = _normalize(img) + 1e-3                                           # impedance proxy
    refl = np.zeros_like(Z)
    refl[1:] = np.abs(Z[1:] - Z[:-1]) / (Z[1:] + Z[:-1])
    refl = np.clip(refl * p.reflect_scale, 0.0, 1.0) * inner             # (1) reflection
    scatter = p.scatter_scale * Z * inner                                # (2) backscatter

    depth_cm = np.asarray(depth_mm, dtype=float) / 10.0                  # (3) attenuation / TGC
    atten_db = 2.0 * p.atten_db_cm_mhz * p.freq_mhz * depth_cm - p.tgc_db_cm * depth_cm
    atten = 10.0 ** (-atten_db / 20.0)

    if p.shadow_scale > 0:                                               # (4) shadowing
        trans = np.cumprod(np.clip(1.0 - p.shadow_scale * refl ** 2, 0.0, 1.0), axis=0)
        above = np.ones_like(trans)
        above[1:] = trans[:-1]                                           # transmission ABOVE a pixel
        shadow = above ** 2                                              # down and back
    else:
        shadow = np.ones_like(refl)
    env = (refl + scatter) * atten[:, None] * shadow

    if p.beam_width_px > 0:
        env = gaussian_filter1d(env, p.beam_width_px, axis=1, mode="nearest")
    speckled = env
    if p.speckle_sigma > 0:                                              # (5) speckle
        speckled = env * np.random.default_rng(p.seed).lognormal(0.0, p.speckle_sigma, env.shape)

    db = 20.0 * np.log10(speckled + 1e-6)                                # (6) log compression
    db -= db[inner].max() if inner.any() else db.max()
    db += p.gain_db
    out = np.clip((db + p.dynamic_range_db) / p.dynamic_range_db, 0.0, 1.0) * mask
    return {"reflection": refl, "backscatter": scatter, "attenuation": np.broadcast_to(atten[:, None], refl.shape),
            "shadow": shadow, "envelope": env, "speckled": speckled, "bmode": out}


def bmode(intensity: np.ndarray, depth_mm: np.ndarray, params: PhysicsParams | None = None,
          mask: np.ndarray | None = None) -> np.ndarray:
    """B-mode image in ``[0, 1]`` from a ``(depth, lateral)`` intensity image.

    ``depth_mm`` is the per-row depth. ``mask`` is the fan-content region; by default every
    pixel brighter than 2 % of the maximum. The content/background border is eroded away
    before computing gradients so it is not mistaken for a strong interface.
    """
    return bmode_stages(intensity, depth_mm, params, mask)["bmode"]


def couple_to_skin(sector: np.ndarray, support: np.ndarray, rel_threshold: float = 0.5) -> np.ndarray:
    """Fill the air between the probe face and the skin with the first tissue value of each line.

    A real probe indents the tissue and is acoustically coupled (gel), but a rigid CBCT slice keeps
    an air gap under the edges of the curved face. Left as air, the skin becomes a near-total
    reflector whose shadow stripes every scan line; filled, the beam enters the tissue directly.
    """
    img = np.array(sector, dtype=float, copy=True)
    inside = img[support]
    if inside.size == 0:
        return img
    tissue = (img > rel_threshold * np.median(inside)) & support     # half of typical tissue
    for c in np.flatnonzero(tissue.any(axis=0)):
        first = int(np.argmax(tissue[:, c]))
        gap = support[:first, c]
        img[:first, c][gap] = img[first, c]
    return img


def render_display(cbct_sector: np.ndarray, depth_mm: float = 93.0,
                   params: PhysicsParams | None = None, support: np.ndarray | None = None) -> np.ndarray:
    """Physics render of a CBCT sector on the US display grid.

    Rows of the display grid are used as the depth axis (``depth_mm`` spread over the image
    height) -- a close approximation for a deep-apex convex probe. Pass the fan ``support`` to
    couple the probe to the skin (:func:`couple_to_skin`) and to keep the output inside the fan.
    """
    sector = np.asarray(cbct_sector, dtype=float)
    if support is not None:
        sector = couple_to_skin(sector, support)
    out = bmode(sector, np.linspace(0.0, depth_mm, sector.shape[0]), params)
    return out * support if support is not None else out
