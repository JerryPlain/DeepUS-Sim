#!/usr/bin/env python
"""Pipeline teaser: the five stages of DeepUS-Sim, each with a real thumbnail.

    python scripts/plot_pipeline.py --cut runs/cut_paired/generator.pt --out docs/assets/pipeline

(1) CBCT + robotic sweeps  ->  (2) calibrate (rig chain, fitted fan)  ->  (3) LC2 registration
->  (4) render (physics | CUT)  ->  (5) novel views with free labels.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgba
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from _common import CBCT, FAN, LABELS, LC2_DIR, SEQUENCES, lc2_path
from deepussim.calib import UsFan
from deepussim.data import load_sequence, load_volume
from deepussim.labels import LIVER
from deepussim.lc2 import load_registration
from deepussim.render.neural import NeuralRenderer
from deepussim.render.physics import render_display
from deepussim.reslice import cbct_on_us_grid, labels_on_us_grid
from deepussim.trajectory import tilt_pose
from deepussim.viz.style import TYPE, WIDTH, C, apply_style, save

STAGES = [
    ("Inputs", "CBCT + robotic US sweeps"),
    ("Calibrate", r"hand-eye, skin seat, US fan"),
    ("Register", r"LC2, one rigid fix per sweep"),
    ("Render", r"physics $\cdot$ learned (CUT)"),
    ("Scale", r"novel tilts $+$ free labels"),
]


def stretch(img, support, hi=99.5):
    return np.clip(img / max(np.percentile(img[support], hi), 1e-6), 0, 1) * support


def checkerboard(a: np.ndarray, b: np.ndarray, n: int = 5) -> np.ndarray:
    rr, cc = np.indices(a.shape)
    tiles = ((rr * n // a.shape[0]) + (cc * n // a.shape[1])) % 2 == 0
    return np.where(tiles, a, b)


def fit_to_aspect(img: np.ndarray, aspect: float) -> np.ndarray:
    """Zero-pad ``img`` (centred) to height / width == ``aspect`` -- no distortion."""
    h, w = img.shape
    if h / w < aspect:
        pad = int(round(aspect * w)) - h
        return np.pad(img, ((pad // 2, pad - pad // 2), (0, 0)))
    pad = int(round(h / aspect)) - w
    return np.pad(img, ((0, 0), (pad // 2, pad - pad // 2)))


def fan_outline(fan: UsFan, ax, box, color):
    """The fitted sector boundary over the frame."""
    ax.contour(fan.support_mask()[box].astype(float), [0.5], colors=[color], linewidths=0.8)


def smooth_contour(ax, mask: np.ndarray, color: str, sigma: float = 2.0):
    from scipy.ndimage import gaussian_filter

    ax.contour(gaussian_filter(mask.astype(float), sigma), [0.5], colors=[color], linewidths=0.7)


def overlay(us: np.ndarray, mask: np.ndarray, color: str, alpha: float = 0.25) -> np.ndarray:
    rgb = np.repeat(us[..., None], 3, axis=2)
    rgb[mask] = (1 - alpha) * rgb[mask] + alpha * np.asarray(to_rgba(color)[:3])
    return rgb


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frame", default="scan1:3", help="<scan>:<registered idx>")
    ap.add_argument("--cut", type=Path, required=True)
    ap.add_argument("--tilt-deg", type=float, nargs=2, default=(-16.0, 12.0))
    ap.add_argument("--volume", type=Path, default=CBCT)
    ap.add_argument("--labels", type=Path, default=LABELS)
    ap.add_argument("--sequences", type=Path, default=SEQUENCES)
    ap.add_argument("--lc2-dir", type=Path, default=LC2_DIR)
    ap.add_argument("--fan", type=Path, default=FAN)
    ap.add_argument("--out", type=Path, default=Path("docs/assets/pipeline"))
    args = ap.parse_args()

    volume, labels, fan = load_volume(args.volume), load_volume(args.labels), UsFan.load(args.fan)
    name, k = args.frame.split(":")
    seq = load_sequence(args.sequences / f"{name}.npz")
    reg = load_registration(lc2_path(args.lc2_dir, name))
    pose = reg["refined_poses"][int(k)]
    support = fan.support_mask()
    rows, cols = np.flatnonzero(support.any(1)), np.flatnonzero(support.any(0))
    box = (slice(max(rows[0] - 4, 0), rows[-1] + 5), slice(max(cols[0] - 4, 0), cols[-1] + 5))

    real = stretch(seq.images[int(reg["indices"][int(k)])] / 255.0, support)
    cbct = cbct_on_us_grid(volume, pose, fan)
    cut = NeuralRenderer(args.cut, "cpu")
    novel_pose = tilt_pose(pose, *args.tilt_deg)
    novel = stretch(cut(cbct_on_us_grid(volume, novel_pose, fan)), support)
    from scipy.ndimage import gaussian_filter
    novel_liver = (gaussian_filter((labels_on_us_grid(labels, novel_pose, fan) == LIVER).astype(float), 6)
                   > 0.5) & support
    phys = stretch(render_display(cbct, support=support), support)
    sim = stretch(cut(cbct), support)
    split = np.where(np.indices(phys.shape)[1] < phys.shape[1] // 2, phys, sim)

    # axial CBCT slice through the middle of the imaged fan, windowed
    vox = volume.mm_to_voxel((pose[:3, 3] + 0.5 * fan.depth_mm * pose[:3, 2])[None])[0]
    ax_slice = volume.data[:, :, int(round(vox[2]))].T
    lo, hi = np.percentile(ax_slice, [1, 99.5])
    ax_slice = np.clip((ax_slice - lo) / (hi - lo), 0, 1)
    ax_slice = fit_to_aspect(ax_slice, (box[0].stop - box[0].start) / (box[1].stop - box[1].start))

    # ---- layout ----------------------------------------------------------------------
    apply_style()
    W, n = WIDTH["text"], len(STAGES)
    gap, left, right = 0.20, 0.02, 0.02
    cw = (W - left - right - gap * (n - 1)) / n            # card width
    iw = cw - 0.10                                          # thumbnail width
    ih = iw * (box[0].stop - box[0].start) / (box[1].stop - box[1].start)
    top_band, title_h, cap_h, pad = 0.30, 0.22, 0.22, 0.05
    ch = title_h + ih + cap_h + pad                         # card height
    H = top_band + ch + 0.04
    fig = plt.figure(figsize=(W, H))
    to_fig = lambda x, y, w, h: (x / W, y / H, w / W, h / H)   # noqa: E731

    card_y = 0.02
    for i, (title, caption) in enumerate(STAGES):
        x = left + i * (cw + gap)
        fig.add_artist(FancyBboxPatch((x / W, card_y / H), cw / W, ch / H,
                                      boxstyle="round,pad=0,rounding_size=0.012",
                                      transform=fig.transFigure, facecolor=to_rgba(C["ours"], 0.06),
                                      edgecolor=to_rgba(C["ours"], 0.55), lw=0.6))
        fig.text((x + cw / 2) / W, (card_y + ch - 0.06) / H, rf"{i + 1}$\,$ {title}",
                 ha="center", va="top", fontsize=TYPE["body"] + 1, color=C["dark"])
        fig.text((x + cw / 2) / W, (card_y + 0.07) / H, caption, ha="center", va="bottom",
                 fontsize=TYPE["tiny"] + 0.5, color="#444444")
        ax = fig.add_axes(to_fig(x + (cw - iw) / 2, card_y + cap_h, iw, ih))
        ax.set_axis_off()
        if i == 0:                                           # CBCT slice + inset of a real frame
            ax.imshow(ax_slice, cmap="gray")
            ins = fig.add_axes(to_fig(x + (cw - iw) / 2 + iw * 0.52, card_y + cap_h + 0.02, iw * 0.46, ih * 0.46))
            ins.imshow(real[box], cmap="gray", vmin=0, vmax=1)
            ins.set_xticks([]), ins.set_yticks([])
            for sp in ins.spines.values():
                sp.set_visible(True)
                sp.set_edgecolor("white")
                sp.set_linewidth(0.6)
        elif i == 1:                                         # fitted fan on the real frame
            ax.imshow(real[box], cmap="gray", vmin=0, vmax=1)
            fan_outline(fan, ax, box, C["yellow"])
        elif i == 2:                                         # CBCT/US checkerboard at the LC2 pose
            ax.imshow(checkerboard(cbct, real)[box], cmap="gray", vmin=0, vmax=1)
        elif i == 3:                                         # physics | CUT
            ax.imshow(split[box], cmap="gray", vmin=0, vmax=1)
            ax.axvline(phys.shape[1] // 2 - box[1].start, color="white", lw=0.6)
            for xx, t in ((0.03, "physics"), (0.97, "CUT")):
                ax.text(xx, 0.04, t, transform=ax.transAxes, color="white", fontsize=TYPE["tiny"],
                        ha="left" if xx < 0.5 else "right", va="bottom")
        else:                                                # novel tilted view + its free label
            ax.imshow(overlay(novel, novel_liver, C["cyan"])[box[0], box[1]])
            if novel_liver.any():
                smooth_contour(ax, novel_liver[box], C["cyan"])
        if i < n - 1:
            y = card_y + cap_h + ih / 2
            fig.add_artist(FancyArrowPatch(((x + cw + 0.03) / W, y / H), ((x + cw + gap - 0.03) / W, y / H),
                                           transform=fig.transFigure, arrowstyle="-|>", mutation_scale=7,
                                           lw=0.8, color=C["dark"]))

    # group brackets above the cards
    for label, a, b in (("Real-to-Sim: calibrate the simulator with 15 robotic sweeps", 0, 2),
                        ("Sim-to-Scale: generate aligned data", 3, 4)):
        x0, x1 = left + a * (cw + gap), left + b * (cw + gap) + cw
        y = card_y + ch + 0.08
        fig.add_artist(plt.Line2D([x0 / W, x1 / W], [y / H] * 2, color=C["dark"], lw=0.5))
        for xe in (x0, x1):
            fig.add_artist(plt.Line2D([xe / W] * 2, [(y - 0.04) / H, y / H], color=C["dark"], lw=0.5))
        fig.text((x0 + x1) / 2 / W, (y + 0.03) / H, label, ha="center", va="bottom", fontsize=TYPE["body"])
    save(fig, args.out)
    print(f"wrote {args.out}.pdf / .png")


if __name__ == "__main__":
    main()
