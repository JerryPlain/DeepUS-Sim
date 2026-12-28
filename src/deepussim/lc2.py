"""LC2: how well does a CBCT cut explain an ultrasound picture, patch by patch?

US brightness is not a linear function of CBCT intensity, but *locally* a US patch is well explained by a linear
combination of the CBCT intensity and its gradient magnitude (Wein et al., MICCAI 2008/2013)::

    US ~= a * CBCT + b * |grad CBCT| + c          (a, b, c fit per local window)

LC2 is the share of US variance this explains, averaged over windows weighted by their US variance (textured regions
count, black background does not). It lies in [0, 1].

Here it only *checks* the calibration (``scripts/check_calibration.py``), which is fitted with another score. It is no
good for correcting single sweeps: on this phantom, with little texture and strong shadows, a search over a few
millimetres and degrees raises LC2 in every sweep and pulls the picture off the anatomy in every sweep.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter


def gradient_magnitude(img: np.ndarray) -> np.ndarray:
    gy, gx = np.gradient(np.asarray(img, dtype=float))
    return np.hypot(gx, gy)


def lc2_map(us: np.ndarray, ct: np.ndarray, patch: int = 9, eps: float = 1e-6):
    """Per-pixel windowed LC2 and its weight (the window's US variance)."""
    us, ct = np.asarray(us, float), np.asarray(ct, float)
    if us.shape != ct.shape:
        raise ValueError(f"us {us.shape} and ct {ct.shape} must match")
    g = gradient_magnitude(ct)
    # Unit global variance keeps each 2x2 window system well conditioned; LC2 is a ratio,
    # so the rescaling does not change it.
    ct = (ct - ct.mean()) / (ct.std() + eps)
    g = (g - g.mean()) / (g.std() + eps)

    def mean(x):
        return uniform_filter(x, size=patch, mode="nearest")

    Eu, Ec, Eg = mean(us), mean(ct), mean(g)
    Scc, Sgg, Scg = mean(ct * ct) - Ec * Ec, mean(g * g) - Eg * Eg, mean(ct * g) - Ec * Eg
    Scu, Sgu, Suu = mean(ct * us) - Ec * Eu, mean(g * us) - Eg * Eu, mean(us * us) - Eu * Eu

    det = Scc * Sgg - Scg * Scg                      # 2x2 normal equations, Cramer's rule
    ok = np.abs(det) > eps
    det = np.where(ok, det, 1.0)
    a = np.where(ok, (Sgg * Scu - Scg * Sgu) / det, 0.0)
    b = np.where(ok, (Scc * Sgu - Scg * Scu) / det, 0.0)
    lc2 = np.clip((a * Scu + b * Sgu) / (Suu + eps), 0.0, 1.0)
    return lc2, np.clip(Suu, 0.0, None)


def lc2_similarity(us: np.ndarray, ct: np.ndarray, patch: int = 9,
                   mask: np.ndarray | None = None, eps: float = 1e-6) -> float:
    """Scalar LC2: US-variance-weighted mean of the windowed explained variance."""
    lc2, w = lc2_map(us, ct, patch=patch, eps=eps)
    if mask is not None:
        w = w * np.asarray(mask, dtype=float)
    wsum = float(w.sum())
    return float((w * lc2).sum() / wsum) if wsum > eps else 0.0
