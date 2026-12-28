"""Image-quality metrics for generated US, computed inside the fan only.

Three families, each answering a different question:

* **fidelity** (generated vs. the real frame of the same pose) -- masked SSIM / PSNR / L1. Pictures of
  one sweep look alike anyway; whether the *anatomy* is right, ask :mod:`deepussim.eval.anatomy`;
* **realism** (generated *set* vs. real *set*, no alignment) -- pixel-histogram
  Wasserstein-1, Nakagami-``m`` Wasserstein-1 (speckle statistics), and a texture Frechet
  distance on first-order + GLCM features (an FID-style distance that needs no ImageNet net);
* **artifacts / inputs** -- far-field brightness excess (the CUT bottom-rim artifact) and the
  Mahalanobis distance of renderer *inputs* to the training-input manifold.

Realism numbers are reported next to a real-vs-real split "floor" so they are interpretable.
"""
from __future__ import annotations

import numpy as np


def fan_masks(cbct: np.ndarray, thr: float = 1e-4) -> np.ndarray:
    """Per-frame fan mask: where the (normalised) CBCT sector has signal."""
    return np.asarray(cbct) > thr


def norm01(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    lo, hi = float(x.min()), float(x.max())
    return (x - lo) / (hi - lo) if hi - lo > 1e-6 else np.zeros_like(x)


def central_roi(mask: np.ndarray, frac: float = 0.4) -> tuple[slice, slice]:
    """Axis-aligned box around the fan centroid that sits safely inside the sector."""
    ys, xs = np.nonzero(mask)
    cy, cx = int(ys.mean()), int(xs.mean())
    h, w = int((ys.max() - ys.min()) * frac / 2), int((xs.max() - xs.min()) * frac / 2)
    return slice(cy - h, cy + h), slice(cx - w, cx + w)


# --------------------------------------------------------------------------- fidelity
def ssim_psnr_l1(real: np.ndarray, fake: np.ndarray, mask: np.ndarray) -> tuple[float, float, float]:
    from skimage.metrics import structural_similarity

    _, smap = structural_similarity(real, fake, data_range=1.0, full=True)
    diff = (real - fake)[mask]
    mse = float(np.mean(diff ** 2))
    psnr = 10.0 * np.log10(1.0 / mse) if mse > 1e-12 else 99.0
    return float(smap[mask].mean()), float(psnr), float(np.mean(np.abs(diff)))


# --------------------------------------------------------------------------- realism
def nakagami_m(img: np.ndarray, mask: np.ndarray) -> float:
    """Nakagami shape ``m = E[I^2]^2 / Var(I^2)``; ~1 for fully developed speckle."""
    p = img[mask].astype(np.float64) ** 2
    var = float(np.var(p))
    return float(np.mean(p) ** 2 / var) if var > 1e-12 else float("nan")


def texture_features(img: np.ndarray, roi: tuple[slice, slice]) -> np.ndarray:
    """First-order (mean, std, skew, kurtosis) + GLCM (contrast, homogeneity, energy, corr)."""
    from scipy.stats import kurtosis, skew
    from skimage.feature import graycomatrix, graycoprops

    patch = img[roi]
    flat = patch.ravel()
    first = [flat.mean(), flat.std(), skew(flat), kurtosis(flat)]
    q = np.clip((patch * 7.0).round().astype(np.uint8), 0, 7)
    glcm = graycomatrix(q, distances=[1, 3], angles=[0, np.pi / 2], levels=8,
                        symmetric=True, normed=True)
    tex = [graycoprops(glcm, p).mean() for p in ("contrast", "homogeneity", "energy", "correlation")]
    return np.asarray(first + tex, dtype=np.float64)


def frechet(a: np.ndarray, b: np.ndarray) -> float:
    """Frechet distance between Gaussian fits of two feature sets (the FID formula)."""
    from scipy.linalg import sqrtm

    c1 = np.cov(a, rowvar=False) + 1e-6 * np.eye(a.shape[1])
    c2 = np.cov(b, rowvar=False) + 1e-6 * np.eye(b.shape[1])
    covmean = sqrtm(c1 @ c2)
    covmean = covmean.real if np.iscomplexobj(covmean) else covmean
    return float(np.sum((a.mean(0) - b.mean(0)) ** 2) + np.trace(c1 + c2 - 2.0 * covmean))


def sample_pixels(stack: np.ndarray, masks: np.ndarray, n: int, seed: int = 0) -> np.ndarray:
    pool = stack[masks]
    if len(pool) > n:
        pool = pool[np.random.RandomState(seed).choice(len(pool), n, replace=False)]
    return pool


def wasserstein(a: np.ndarray, b: np.ndarray) -> float:
    from scipy.stats import wasserstein_distance

    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(wasserstein_distance(a[np.isfinite(a)], b[np.isfinite(b)]))


def realism_vs_real(gen: np.ndarray, gen_masks: np.ndarray, real: np.ndarray,
                    real_masks: np.ndarray) -> dict:
    """GT-free realism of a generated set against the real set, with real-vs-real floors."""
    groi = central_roi(gen_masks.mean(0) > 0.99)
    rroi = central_roi(real_masks.mean(0) > 0.99)
    gm = np.array([nakagami_m(g, m) for g, m in zip(gen, gen_masks)])
    rm = np.array([nakagami_m(r, m) for r, m in zip(real, real_masks)])
    gf = np.stack([texture_features(norm01(g), groi) for g in gen])
    rf = np.stack([texture_features(norm01(r), rroi) for r in real])
    h = len(real) // 2
    rm_f = rm[np.isfinite(rm)]
    return {
        "hist_w1": wasserstein(sample_pixels(gen, gen_masks, 200_000),
                               sample_pixels(real, real_masks, 200_000)),
        "hist_w1_floor": wasserstein(sample_pixels(real[:h], real_masks[:h], 100_000),
                                     sample_pixels(real[h:], real_masks[h:], 100_000)),
        "nakagami_w1": wasserstein(gm, rm),
        "nakagami_w1_floor": wasserstein(rm_f[:h], rm_f[h:]),
        "texture_frechet": frechet(gf, rf),
        "texture_frechet_floor": frechet(rf[:h], rf[h:]),
    }


# --------------------------------------------------------------------------- artifacts
def far_field_excess(imgs: np.ndarray, masks: np.ndarray, frac: float = 0.15) -> np.ndarray:
    """Per frame: mean of the deepest ``frac`` of in-fan rows minus the in-fan mean.

    Large positive values flag the bright far-field band that real US does not produce.
    """
    out = np.zeros(len(imgs))
    for i, (img, m) in enumerate(zip(imgs, masks)):
        rows = np.flatnonzero(m.any(axis=1))
        if len(rows) < 8:
            continue
        cut = rows[int(len(rows) * (1 - frac))]
        deep, allv = img[cut:][m[cut:]], img[m]
        if deep.size and allv.size:
            out[i] = float(deep.mean() - allv.mean())
    return out


def mahalanobis(x: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Distance of each row of ``x`` to the Gaussian fit of ``ref`` (ridge-regularised)."""
    mu = ref.mean(0)
    cov_inv = np.linalg.inv(np.cov(ref, rowvar=False) + 1e-6 * np.eye(ref.shape[1]))
    d = x - mu
    return np.sqrt(np.einsum("ni,ij,nj->n", d, cov_inv, d))


def frame_diversity(images: np.ndarray, max_frames: int = 120) -> float:
    """Mean across-frame pixel standard deviation inside the common fan.

    A guard against mode collapse: a generator that emits near-identical frames can still match
    real US on distribution-level scores (histograms, AUCs), but its diversity drops far below
    that of real US.
    """
    x = np.asarray(images[:max_frames], dtype=np.float32)
    if x.max() > 1.5:
        x = x / 255.0
    fan = x.mean(0) > 0.02
    return float(x[:, fan].std(0).mean()) if fan.any() else 0.0
