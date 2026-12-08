#!/usr/bin/env python
"""The CBCT -> US figure of the README: the three renderers on one registered frame (PDF + PNG).

    row 1  physics, step by step: the CBCT on the US grid, (1) reflection at interfaces,
           (2) + diffuse backscatter, (3-4) x depth attenuation and shadowing, (5) x speckle,
           (6) log compression = the physics B-mode
    row 2  CUT: the CBCT on the US grid through a generator trained on registered real frames
    row 3  physics-refined: the physics B-mode through a generator trained the same way
    right  the real B-mode at the same pose

    python scripts/plot_renderers.py --cut runs/cut_paired/generator.pt \\
        --refined runs/cut_physics_refined/generator.pt --out docs/assets/renderers
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from _common import CBCT, FAN, LC2_DIR, SEQUENCES, lc2_path
from deepussim.calib import UsFan
from deepussim.data import load_sequence, load_volume
from deepussim.lc2 import load_registration
from deepussim.render.neural import NeuralRenderer
from deepussim.render.physics import bmode_stages, couple_to_skin, render_display
from deepussim.reslice import cbct_on_us_grid
from deepussim.viz.style import TYPE, WIDTH, apply_style, save

BOLD = FontProperties(fname=str(Path(mpl.get_data_path()) / "fonts" / "ttf" / "cmb10.ttf"))
INK, MUTED = "#1f2430", "#5b6270"
ROWS = [("physics", "interpretable acoustics, no training", INK),
        ("CUT", "learned CBCT-to-US translation", INK),
        ("physics-refined", "physics first, learned texture on top", INK)]


def stretch(img, support, hi=99.5):
    return np.clip(img / max(np.percentile(img[support], hi), 1e-6), 0, 1) * support


def log_view(x, support, floor_db=40.0):
    """Display a linear-amplitude map on a dB scale (as the B-mode would)."""
    db = 20 * np.log10(np.abs(x) + 1e-6)
    db -= np.percentile(db[support], 99.5)
    return np.clip((db + floor_db) / floor_db, 0, 1) * support


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cut", type=Path, required=True)
    ap.add_argument("--refined", type=Path, default=Path("runs/cut_physics_refined/generator.pt"))
    ap.add_argument("--frame", default="scan1:3", help="<scan>:<registered idx>")
    ap.add_argument("--volume", type=Path, default=CBCT)
    ap.add_argument("--sequences", type=Path, default=SEQUENCES)
    ap.add_argument("--lc2-dir", type=Path, default=LC2_DIR)
    ap.add_argument("--fan", type=Path, default=FAN)
    ap.add_argument("--depth-mm", type=float, default=93.0)
    ap.add_argument("--out", type=Path, default=Path("docs/assets/renderers"))
    args = ap.parse_args()

    volume, fan = load_volume(args.volume), UsFan.load(args.fan)
    support = fan.support_mask()
    rows, cols = np.flatnonzero(support.any(1)), np.flatnonzero(support.any(0))
    box = (slice(max(rows[0] - 3, 0), rows[-1] + 4), slice(max(cols[0] - 3, 0), cols[-1] + 4))
    name, k = args.frame.split(":")
    reg = load_registration(lc2_path(args.lc2_dir, name))
    pose = reg["refined_poses"][int(k)]
    real = stretch(load_sequence(args.sequences / f"{name}.npz").images[int(reg["indices"][int(k)])] / 255.0,
                   support)
    cbct = cbct_on_us_grid(volume, pose, fan)
    st = bmode_stages(couple_to_skin(cbct, support), np.linspace(0.0, args.depth_mm, cbct.shape[0]))
    phys = render_display(cbct, args.depth_mm, support=support)
    cut = stretch(NeuralRenderer(args.cut, "cpu")(cbct), support)
    refined = stretch(NeuralRenderer(args.refined, "cpu")(phys), support)
    ct_show = np.clip(cbct / max(np.percentile(cbct[support], 99.5), 1e-6), 0, 1) * support

    physics_row = [("CBCT on the US grid", ct_show),
                   ("1  reflection", log_view(st["reflection"], support)),
                   ("2  + backscatter", log_view(st["reflection"] + st["backscatter"], support)),
                   (r"3-4  $\times$ attenuation, shadow", log_view(st["envelope"], support)),
                   (r"5  $\times$ speckle", log_view(st["speckled"], support)),
                   ("6  log compression", stretch(phys, support))]

    # ---- layout (inches) -----------------------------------------------------------------------
    apply_style()
    W = WIDTH["text"]
    n_cols, gap, left, right_w = 6, 0.05, 0.02, 1.0
    tw = (W - left - right_w - 0.12 - gap * (n_cols - 1)) / n_cols
    th = tw * (box[0].stop - box[0].start) / (box[1].stop - box[1].start)
    head, row_head, row_gap = 0.05, 0.34, 0.08
    H = head + 3 * (row_head + th) + 2 * row_gap + 0.04
    fig = plt.figure(figsize=(W, H))

    def add(img, x, y, w=tw, h=th):
        ax = fig.add_axes((x / W, y / H, w / W, h / H))
        ax.imshow(img[box] if img.ndim == 2 else img[box[0], box[1]], cmap="gray", vmin=0, vmax=1,
                  interpolation="lanczos")
        ax.set_axis_off()
        return ax

    def arrow(x0, x1, y, color=INK):
        fig.add_artist(FancyArrowPatch((x0 / W, y / H), (x1 / W, y / H), transform=fig.transFigure,
                                       arrowstyle="-|>", mutation_scale=6, lw=0.7, color=color))

    renderer = fig.canvas.get_renderer()

    def row_title(r, y):
        title, sub, color = ROWS[r]
        t = fig.text(left / W, (y + th + 0.215) / H, title, fontproperties=BOLD, fontsize=7.6, color=color,
                     va="center")
        x_end = t.get_window_extent(renderer).x1 / fig.dpi             # measured width, inches
        fig.text((x_end + 0.08) / W, (y + th + 0.215) / H, sub, fontsize=TYPE["tiny"], color=MUTED, va="center")

    ys = [H - head - row_head - th - r * (row_head + th + row_gap) for r in range(3)]
    xs = [left + c * (tw + gap) for c in range(n_cols)]

    # row 1: the physics model, step by step
    row_title(0, ys[0])
    for c, (label, img) in enumerate(physics_row):
        add(img, xs[c], ys[0])
        fig.text((xs[c] + tw / 2) / W, (ys[0] + th + 0.06) / H, label, ha="center", va="bottom",
                 fontsize=TYPE["tiny"] - 0.6, color=INK if c else MUTED)

    # rows 2-3: learned generators, drawn as a box spanning the middle columns
    for r, (src_label, src, out, note) in enumerate(
            [("CBCT on the US grid", ct_show, cut, "generator trained on 150 registered real frames: "
              r"PatchGAN + PatchNCE + L1 to the real frame"),
             ("physics B-mode", stretch(phys, support), refined, "the same generator, trained with the physics "
              "B-mode as input: it only adds texture")], start=1):
        y = ys[r]
        row_title(r, y)
        add(src, xs[0], y)
        fig.text((xs[0] + tw / 2) / W, (y + th + 0.06) / H, src_label, ha="center", va="bottom",
                 fontsize=TYPE["tiny"] - 0.6, color=MUTED)
        bx0, bx1 = xs[1] + 0.05, xs[4] + tw - 0.05
        fig.add_artist(FancyBboxPatch((bx0 / W, (y + th * 0.22) / H), (bx1 - bx0) / W, (th * 0.56) / H,
                                      boxstyle="round,pad=0,rounding_size=0.015", transform=fig.transFigure,
                                      facecolor="#f5f6f8", edgecolor=INK, lw=0.5, mutation_aspect=W / H))
        fig.text(((bx0 + bx1) / 2) / W, (y + th * 0.58) / H, "CUT generator (ResNet)", ha="center", va="center",
                 fontsize=TYPE["small"], color=INK)
        fig.text(((bx0 + bx1) / 2) / W, (y + th * 0.38) / H, note, ha="center", va="center",
                 fontsize=TYPE["tiny"] - 0.9, color=MUTED)
        arrow(xs[0] + tw + 0.01, bx0 - 0.01, y + th / 2)
        arrow(bx1 + 0.01, xs[5] - 0.01, y + th / 2)
        add(out, xs[5], y)
        fig.text((xs[5] + tw / 2) / W, (y + th + 0.06) / H, ROWS[r][0], ha="center", va="bottom",
                 fontsize=TYPE["tiny"] - 0.6, color=INK)
    for c in range(n_cols - 1):                                    # arrows along the physics row
        arrow(xs[c] + tw + 0.004, xs[c + 1] - 0.004, ys[0] + th / 2, color="#9aa1ad")

    # right: the real frame at the same pose
    rx = W - right_w + 0.06
    rw = right_w - 0.08
    rh = rw * th / tw
    ry = (ys[0] + ys[2] + th) / 2 - rh / 2
    fig.add_artist(plt.Line2D([(rx - 0.06) / W] * 2, [(ys[2]) / H, (ys[0] + th + 0.3) / H], color="#b8bcc4",
                              lw=0.5))
    add(real, rx, ry, rw, rh)
    fig.text((rx + rw / 2) / W, (ry + rh + 0.07) / H, "real B-mode", ha="center", va="bottom",
             fontsize=TYPE["small"], color=INK)
    fig.text((rx + rw / 2) / W, (ry - 0.06) / H, "same pose,\nfor reference", ha="center", va="top",
             fontsize=TYPE["tiny"] - 0.6, color=MUTED, linespacing=1.3)
    save(fig, args.out)
    print(f"wrote {args.out}.pdf / .png")


if __name__ == "__main__":
    main()
