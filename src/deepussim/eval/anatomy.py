"""Do generated pictures follow the anatomy of the real ones?

All pictures of a sweep look alike: bright near the probe, dark far away. Two *unrelated* frames therefore already
correlate at 0.8, and a similarity of 0.8 between a generated and a real frame proves nothing. This common look, the
mean picture of the sweep, is taken out of both sets first. What remains is what changes along the sweep: the anatomy
that comes and goes. A renderer that ignores its input scores 0; one that makes the wrong tissue bright scores below 0.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter

from ..calib.fan import UsFan


def smooth(images: np.ndarray, blur: int = 17, step: int = 8) -> np.ndarray:
    """``(N, H, W)`` pictures without their speckle (mean over ``blur`` px), every ``step``-th pixel."""
    at = slice(step // 2, None, step)
    return np.stack([uniform_filter(np.asarray(im, np.float32), blur)[at, at] for im in images])


def anatomy_correlation(generated: np.ndarray, real: np.ndarray, support: np.ndarray, blur: int = 17,
                        step: int = 8, common: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Per-frame correlation of what changes along ONE sweep. ``generated`` and ``real``: ``(N, H, W)``, in order.

    Returns ``(own, other)``: against the frame's own real picture, and, as a check, against the real picture half a
    sweep away. Only ``own`` should be high. ``common=True`` leaves the common look in: the ordinary similarity.
    """
    inside = smooth(np.asarray(support, np.float32)[None], blur, step)[0] > 0.99
    g, r = (smooth(x, blur, step)[:, inside] for x in (generated, real))
    if not common:
        g, r = g - g.mean(0), r - r.mean(0)

    def correlation(a, b):
        a, b = (x - x.mean(1, keepdims=True) for x in (a, b))
        return (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1) + 1e-12)

    return correlation(g, r), correlation(g, np.roll(r, len(r) // 2, axis=0))


def anatomy_by_sweep(generated: np.ndarray, real: np.ndarray, sweeps: np.ndarray, support: np.ndarray) -> dict:
    """``{sweep: (own, other)}``, the means of :func:`anatomy_correlation` for every sweep of a mixed set."""
    sweeps = np.asarray(sweeps)
    return {str(s): tuple(float(x.mean()) for x in anatomy_correlation(generated[sweeps == s], real[sweeps == s], support))
            for s in dict.fromkeys(sweeps.tolist())}


def nearest_views(poses: np.ndarray, among: np.ndarray, fan: UsFan, points: int = 150) -> tuple[np.ndarray, np.ndarray]:
    """For every pose the most similar one ``among`` others: ``(index, distance in mm)``.

    How far apart are two views? As far as the same pixel lies in the body on average, over the whole fan: a tilt
    counts by what it moves in the depth. Poses are ``T_cbct_from_probe`` in mm. Showing the real picture of the
    nearest view is the simplest renderer there is, the one to beat.
    """
    inside = np.flatnonzero(fan.support_mask())
    pixels = fan.pixel_grid_probe_mm()[:, inside[:: max(1, len(inside) // points)]]
    asked, there = (np.einsum("nij,jk->nik", np.asarray(p, float), pixels)[:, :3] for p in (poses, among))
    apart = [np.linalg.norm(there - view, axis=1).mean(1) for view in asked]
    best = np.array([d.argmin() for d in apart])
    return best, np.array([d[b] for d, b in zip(apart, best)])


def intervals(per_sweep: dict[str, np.ndarray], block: int = 12, draws: int = 4000, seed: int = 0) -> dict:
    """How sure is a mean over frames? 95 % intervals ``{sweep: (low, high)}``, and ``"all"`` for the mean of the sweeps.

    Neighbouring frames show almost the same, so blocks of ``block`` consecutive frames are drawn again and again
    (block bootstrap), and for ``"all"`` whole sweeps as well.
    """
    rng, means = np.random.default_rng(seed), {}
    for sweep, v in per_sweep.items():
        v, n = np.asarray(v, float), len(v)
        k = min(block, n)
        starts = rng.integers(0, n - k + 1, size=(draws, -(-n // k)))
        means[sweep] = v[(starts[..., None] + np.arange(k)).reshape(draws, -1)[:, :n]].mean(1)
    stack = np.stack(list(means.values()))
    means["all"] = np.take_along_axis(stack, rng.integers(0, len(stack), size=stack.shape), axis=0).mean(0)
    return {k: tuple(np.percentile(m, (2.5, 97.5)).tolist()) for k, m in means.items()}
