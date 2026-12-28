#!/usr/bin/env python
"""Overview figure: frames of held-out sweeps through the simulator, plus a novel tilted view.

    python scripts/plot_overview.py --cut runs/cut/generator.pt --refined runs/physics_refined/generator.pt

Columns: (a) real US | (b) CBCT sampled on the US grid at the calibrated pose | (c) the projected
liver label over the real frame | (d) physics B-mode | (e) CUT | (f) physics-refined | (g) the same
contact point with the probe tilted (an unseen view, physics-refined). One row per
``<scan>:<frame of the recording>``.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from _common import CBCT, FAN, LABELS, SEQUENCES, recorded_frame
from deepussim.calib import UsFan
from deepussim.data import load_volume
from deepussim.labels import LIVER
from deepussim.render.neural import NeuralRenderer
from deepussim.render.physics import render_display
from deepussim.reslice import cbct_on_us_grid, labels_on_us_grid
from deepussim.trajectory import tilt_pose
from deepussim.viz.display import crop_box, overlay, smooth_mask, stretch
from deepussim.viz.style import TYPE, WIDTH, C, apply_style, save

GROUPS = [("Real", 0, 0), ("CBCT, calibrated", 1, 2), ("Simulated US", 3, 5), ("Novel view", 6, 6)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", nargs="+", default=["scan11:8", "scan14:238"],
                    help="<scan>:<frame of the recording>")
    ap.add_argument("--cut", type=Path, required=True)
    ap.add_argument("--refined", type=Path, default=Path("runs/physics_refined/generator.pt"))
    ap.add_argument("--tilt-deg", type=float, nargs=2, default=(16.0, 12.0), metavar=("LAT", "ELEV"))
    ap.add_argument("--volume", type=Path, default=CBCT)
    ap.add_argument("--labels", type=Path, default=LABELS)
    ap.add_argument("--sequences", type=Path, default=SEQUENCES)
    ap.add_argument("--fan", type=Path, default=FAN)
    ap.add_argument("--out", type=Path, default=Path("docs/assets/overview"))
    args = ap.parse_args()

    volume, labels, fan = load_volume(args.volume), load_volume(args.labels), UsFan.load(args.fan)
    cut, refined = NeuralRenderer(args.cut, "cpu"), NeuralRenderer(args.refined, "cpu")
    support = fan.support_mask()
    box = crop_box(support)
    la, el = args.tilt_deg
    heads = ["B-mode", "CBCT", "liver label", "physics", "CUT", "physics-refined",
             rf"${la:+.0f}\!^\circ$, ${el:+.0f}\!^\circ$"]

    rows = []
    for spec in args.frames:
        name = spec.split(":")[0]
        picture, pose = recorded_frame(spec, args.sequences)
        real = stretch(picture, support)
        cbct = cbct_on_us_grid(volume, pose, fan)
        liver = smooth_mask(labels_on_us_grid(labels, pose, fan) == LIVER) & support
        physics = render_display(cbct, fan)
        novel = refined(render_display(cbct_on_us_grid(volume, tilt_pose(pose, la, el), fan), fan))
        rows.append((name, [real, cbct, overlay(real, liver, C["cyan"])]
                     + [stretch(us, support) for us in (physics, cut(cbct), refined(physics), novel)], liver))

    # ---- exact grid layout (inches) -----------------------------------------------------
    apply_style()
    n_rows, n_cols = len(rows), len(heads)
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
        fig.text(x, y_head, f"({'abcdefg'[c]}) {h}", ha="center", va="bottom", fontsize=TYPE["small"])
    for label, c0, c1 in GROUPS:
        x0 = (left + c0 * (pw + gap) + 0.02) / W
        x1 = (left + c1 * (pw + gap) + pw - 0.02) / W
        fig.add_artist(plt.Line2D([x0, x1], [y_group - 0.02 / H] * 2, color=C["dark"], lw=0.5))
        fig.text((x0 + x1) / 2, y_group, label, ha="center", va="bottom", fontsize=TYPE["body"])
    save(fig, args.out)
    print(f"wrote {args.out}.pdf / .png")


if __name__ == "__main__":
    main()
