"""How strongly does tissue of a given CBCT grey value echo, and what does an air gap under the probe cost?

A CBCT measures density, ultrasound measures scattering, and the one does not follow from the other. The usual guess, denser
tissue echoes more, is wrong for our phantom. With a calibrated rig the relation can be measured, on paired frames: every
pixel of a real picture comes with the grey value of the CBCT at the same place. For the scan lines in contact

    picture  =  clip(1 + (gain + echo[grey value] - fall * depth) / dynamic range,  0, 1)

is fitted with the smallest absolute error. The clipping belongs into the fit: a vessel is black, and black says "at most
this much".
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import uniform_filter

from ..render.physics import gap_under_probe
from .fan import UsFan, unwrap_fan

#: the echo is measured at these grey values, the coupling at these gaps (mm), and both are interpolated in between
GAPS = (0.0, 2.0, 4.0, 6.0, 8.0, 11.0, 15.0, 25.0)
GREY = (0.15, 0.30, 0.36, 0.42, 0.48, 0.53, 0.58, 0.63, 0.68, 0.75, 0.90)
IN_CONTACT = 0.10                   # mean brightness 5-25 mm below the probe of a line that carries a picture


@dataclass
class EchoFit:
    grey: list[float]
    echo_db: list[float]            # relative to the brightest tissue
    gain_db: float                  # that tissue at the probe face, relative to white
    fall_db_cm: float               # darkening with depth, after the scanner's own compensation
    gap_mm: list[float]
    coupling_db: list[float]        # what an air gap of this size costs, on average
    error: float                    # mean absolute error of the fit, display units


def to_lines(images: np.ndarray, fan: UsFan, n_ax: int = 187, n_lat: int = 96, blur: int = 7, jobs: int = 8) -> np.ndarray:
    """``(N, H, W)`` display images (uint8 or ``[0, 1]``) without their speckle, on ``(N, n_ax, n_lat)`` scan lines."""
    def one(image):
        image = np.asarray(image)
        image = image.astype(np.float32) / (255.0 if image.dtype == np.uint8 else 1.0)
        return unwrap_fan(uniform_filter(image, blur) if blur > 1 else image, fan, n_ax, n_lat).astype(np.float32)

    with ThreadPoolExecutor(jobs) as pool:
        return np.stack(list(pool.map(one, images)))


def fit_echoes(cuts: np.ndarray, real: np.ndarray, fan: UsFan, dynamic_range_db: float = 50.0, points: int = 1_500_000,
               steps: int = 500, seed: int = 0, jobs: int = 8) -> EchoFit:
    """``cuts`` (CBCT in grey values) and ``real``: pixel-aligned ``(N, H, W)`` display images of the same frames."""
    import torch

    c, u = to_lines(cuts, fan, blur=1, jobs=jobs), to_lines(real, fan, jobs=jobs)
    depth = np.linspace(0.0, fan.depth_mm, c.shape[1])
    gap = np.stack([gap_under_probe(x, depth) for x in c])
    touching = u[:, (depth > 5) & (depth < 25)].mean(axis=1) > IN_CONTACT

    use = np.repeat(touching[:, None], len(depth), axis=1) & (c > 0.03)
    use &= (depth[None, :, None] > 6) & (depth[None, :, None] > gap[:, None] + 1)       # below the skin
    r = fan.r0_px + depth / fan.spacing_mm                                               # and on the picture
    theta = np.deg2rad(np.linspace(-fan.fov_deg / 2, fan.fov_deg / 2, c.shape[2]))
    col, row = fan.apex_x_px + np.outer(r, np.sin(theta)), fan.apex_y_px + np.outer(r, np.cos(theta))
    use &= ((col >= 0) & (col < fan.cols - 1) & (row >= 0) & (row < fan.rows - 1))[None]
    at = np.argwhere(use)
    at = at[np.random.default_rng(seed).permutation(len(at))[:points]]

    torch.manual_seed(seed)
    g, y = (torch.tensor(x[tuple(at.T)]) for x in (c, u))
    d = torch.tensor(depth[at[:, 1]] / 10.0, dtype=torch.float32)
    knots = torch.tensor(GREY)
    left = (torch.bucketize(g, knots) - 1).clamp(0, len(knots) - 2)
    weight = ((g - knots[left]) / (knots[left + 1] - knots[left])).clamp(0, 1)
    echo, gain, fall = (torch.tensor(v, requires_grad=True) for v in (np.zeros(len(GREY), np.float32), -32.0, 2.0))
    adam = torch.optim.Adam([{"params": [echo, gain], "lr": 0.3}, {"params": [fall], "lr": 0.03}])
    plan = torch.optim.lr_scheduler.CosineAnnealingLR(adam, steps)
    for _ in range(steps):
        b = torch.randint(0, len(g), (min(len(g), 200_000),))
        e = echo[left[b]] * (1 - weight[b]) + echo[left[b] + 1] * weight[b]
        level = 1 + (gain - fall * d[b] + e) / dynamic_range_db
        error = (torch.where(level > 0, level, 0.01 * level) - y[b]).abs().mean()        # leaky below black
        bend = (echo[2:] - 2 * echo[1:-1] + echo[:-2]).square().mean()
        loss = error + 2e-5 * bend
        adam.zero_grad()
        loss.backward()
        adam.step()
        plan.step()
    echo, gain, fall, error = (v.detach() for v in (echo, gain, fall, error))
    # the coupling: how much darker than predicted the first centimetres are, by the size of the gap
    expected = 1 + (float(gain) - float(fall) * depth[:, None] / 10.0 + np.interp(c, GREY, echo.numpy())) / dynamic_range_db
    near = np.broadcast_to(((depth > 8) & (depth < 30))[:, None], c.shape[1:]) & (depth[:, None] > gap[:, None] + 1) & (c > 0.03)
    darker = np.where(near.any(axis=1), ((u - expected) * near).sum(axis=1) / np.maximum(near.sum(axis=1), 1), np.nan)
    hats = np.maximum(0, [np.interp(gap, GAPS, np.eye(len(GAPS))[k]) for k in range(len(GAPS))]) * np.isfinite(darker)
    loss = np.array([(h * np.nan_to_num(darker)).sum() / h.sum() for h in hats]) * dynamic_range_db
    top = float(echo.max())
    return EchoFit(list(GREY), [round(float(v) - top, 1) for v in echo], round(float(gain) + top, 1), round(float(fall), 2),
                   list(GAPS), [round(float(v - loss[0]), 1) for v in loss], round(float(error), 4))
