#!/usr/bin/env python
"""Overview figure: registered frames through the simulator, plus a novel tilted view.

    python scripts/plot_overview.py --cut runs/cut_paired/generator.pt --out docs/assets/overview

Columns: (a) real US | (b) CBCT sampled on the US grid at the LC2 pose | (c) the projected
liver label over the real frame | (d) physics B-mode | (e) CUT | (f) the same contact point
with the probe tilted (an unseen view, CUT). One row per ``<scan>:<registered index>``.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgba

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

GROUPS = [("Real", 0, 0), ("CBCT, registered", 1, 2), ("Simulated US", 3, 4), ("Novel view", 5, 5)]


def crop_box(mask: np.ndarray, pad: int = 4):
    rows, cols = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
    return slice(max(rows[0] - pad, 0), rows[-1] + pad + 1), slice(max(cols[0] - pad, 0), cols[-1] + pad + 1)


def stretch(img: np.ndarray, support: np.ndarray, hi: float = 99.5) -> np.ndarray:
    """Display-only contrast stretch inside the fan (US frames are dark as recorded)."""
    top = np.percentile(img[support], hi)
    return np.clip(img / max(top, 1e-6), 0, 1) * support


def smooth_mask(mask: np.ndarray, sigma: float = 3.0) -> np.ndarray:
    """Soften the voxel staircase of a projected label for display."""
    from scipy.ndimage import gaussian_filter

    return gaussian_filter(mask.astype(float), sigma) > 0.5


def overlay(us: np.ndarray, mask: np.ndarray, color: str, alpha: float = 0.30) -> np.ndarray:
    rgb = np.repeat(us[..., None], 3, axis=2)
    rgb[mask] = (1 - alpha) * rgb[mask] + alpha * np.asarray(to_rgba(color)[:3])
    return rgb


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", nargs="+", default=["scan1:3", "scan7:5"], help="<scan>:<registered idx>")
    ap.add_argument("--cut", type=Path, required=True)
    ap.add_argument("--tilt-deg", type=float, nargs=2, default=(16.0, 12.0), metavar=("LAT", "ELEV"))
    ap.add_argument("--volume", type=Path, default=CBCT)
    ap.add_argument("--labels", type=Path, default=LABELS)
    ap.add_argument("--sequences", type=Path, default=SEQUENCES)
    ap.add_argument("--lc2-dir", type=Path, default=LC2_DIR)
    ap.add_argument("--fan", type=Path, default=FAN)
    ap.add_argument("--out", type=Path, default=Path("docs/assets/overview"))
    args = ap.parse_args()

    volume, labels, fan = load_volume(args.volume), load_volume(args.labels), UsFan.load(args.fan)
    cut = NeuralRenderer(args.cut, "cpu")
    support = fan.support_mask()
    box = crop_box(support)
    la, el = args.tilt_deg
    heads = ["B-mode", "CBCT intensity", "free liver label", "physics", "CUT",
             rf"tilted (${la:+.0f}\!^\circ$, ${el:+.0f}\!^\circ$)"]

    rows = []
    for spec in args.frames:
        name, k = spec.split(":")
        seq = load_sequence(args.sequences / f"{name}.npz")
        reg = load_registration(lc2_path(args.lc2_dir, name))
        pose = reg["refined_poses"][int(k)]
        real = stretch(seq.images[int(reg["indices"][int(k)])] / 255.0, support)
        cbct = cbct_on_us_grid(volume, pose, fan)
        liver = smooth_mask(labels_on_us_grid(labels, pose, fan) == LIVER) & support
        novel = cut(cbct_on_us_grid(volume, tilt_pose(pose, la, el), fan))
        rows.append((name, [real, cbct, overlay(real, liver, C["cyan"]),
                            stretch(render_display(cbct, support=support), support), stretch(cut(cbct), support),
                            stretch(novel, support)], liver))

    # ---- exact grid layout (inches) -----------------------------------------------------
    apply_style()
    n_rows, n_cols = len(rows), 6
    W, left, right, gap, top, bottom = WIDTH["text"], 0.16, 0.01, 0.035, 0.36, 0.01
    pw = (W - left - right - gap * (n_cols - 1)) / n_cols
    ph = pw * (box[0].stop - box[0].start) / (box[1].stop - box[1].start)
    H = top + bottom + n_rows * ph + (n_rows - 1) * gap
    fig = plt.figure(figsize=(W, H))

    def ax_at(r, c):
        x = left + c * (pw + gap)
        y = H - top - (r + 1) * ph - r * gap
        return fig.add_axes((x / W, y / H, pw / W, ph / H))

    for r, (name, panels, liver) in enumerate(rows):
        for c, img in enumerate(panels):
            ax = ax_at(r, c)
            ax.imshow(img[box] if img.ndim == 2 else img[box[0], box[1]], cmap="gray", vmin=0, vmax=1,
                      interpolation="lanczos")
            if c == 2 and liver.any():
                from scipy.ndimage import gaussian_filter

                ax.contour(gaussian_filter(liver[box].astype(float), 2.0), [0.5], colors=[C["cyan"]],
                           linewidths=0.7)
            ax.set_axis_off()
            if c == 0:
                fig.text((left - 0.05) / W, (H - top - r * (ph + gap) - ph / 2) / H,
                         f"sweep {name.replace('scan', '')}", rotation=90, ha="center", va="center",
                         fontsize=TYPE["small"])

    # two-level column headers: group (with a rule) above, panel name below
    y_head = (H - top + 0.07) / H
    y_group = (H - top + 0.24) / H
    for c, h in enumerate(heads):
        x = (left + c * (pw + gap) + pw / 2) / W
        fig.text(x, y_head, f"({'abcdef'[c]}) {h}", ha="center", va="bottom", fontsize=TYPE["small"])
    for label, c0, c1 in GROUPS:
        x0 = (left + c0 * (pw + gap) + 0.02) / W
        x1 = (left + c1 * (pw + gap) + pw - 0.02) / W
        fig.add_artist(plt.Line2D([x0, x1], [y_group - 0.02 / H] * 2, color=C["dark"], lw=0.5))
        fig.text((x0 + x1) / 2, y_group, label, ha="center", va="bottom", fontsize=TYPE["body"])
    save(fig, args.out)
    print(f"wrote {args.out}.pdf / .png")


if __name__ == "__main__":
    main()
