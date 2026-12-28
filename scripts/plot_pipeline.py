#!/usr/bin/env python
"""Overview figure of the README: DeepUS-Sim as a real -> sim -> real loop.

    python scripts/plot_pipeline.py --cut runs/cut/generator.pt --refined runs/physics_refined/generator.pt

Real -> Sim    1 collect     a CBCT slice and a real B-mode frame of a robotic sweep
               2 calibrate   one rig for all sweeps puts every frame into the CBCT (CBCT / US checkerboard)
Sim            3 render      CBCT -> US: physics | CUT | physics-refined
               4 scale       tilted imaging planes at one real contact point
Sim -> Real    5 check       does a generated frame show the anatomy of its own real frame? Correlation with it,
                             and with a real frame from elsewhere in the sweep (scripts/eval_renderer.py)
               6 use         a real test frame and its liver label: generated frames join the training
                             set of a downstream model, which is tested on held-out real sweeps

Every thumbnail is computed from the data; the key numbers come from the evaluation outputs.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyArrowPatch, Rectangle
from scipy.ndimage import gaussian_filter

from _common import CBCT, FAN, LABELS, SEQUENCES, recorded_frame
from deepussim.calib import UsFan
from deepussim.data import load_volume
from deepussim.render.neural import NeuralRenderer
from deepussim.render.physics import render_display
from deepussim.reslice import cbct_on_us_grid, grey
from deepussim.viz.display import crop_box, overlay, smooth_mask, stretch
from deepussim.viz.style import TYPE, WIDTH, C, apply_style, save
from plot_scaleup import TILT_COLORS, TILTS, cross_section

BOLD = FontProperties(fname=str(Path(mpl.get_data_path()) / "fonts" / "ttf" / "cmb10.ttf"))
INK, MUTED = "#1f2430", "#5b6270"
ZONES = [(r"Real $\rightarrow$ Sim: anchor the simulator to real scans", "", "", ""),
         ("Sim: generate aligned, labelled data", "", "", ""),
         (r"Sim $\rightarrow$ Real: does it help on real data?", "", "", "")]
CARDS = [("Collect", "CBCT and robotic sweeps", ""),
         ("Calibrate", "one rig for all sweeps", ""),
         ("Render", "physics, CUT, refined", ""),
         ("Scale", "tilt at real contact points", ""),
         ("Check", "right frame vs wrong (grey)", ""),
         ("Use", "train with it, test on real", "")]


def checkerboard(a: np.ndarray, b: np.ndarray, n: int = 5) -> np.ndarray:
    rr, cc = np.indices(a.shape)
    tiles = ((rr * n // a.shape[0]) + (cc * n // a.shape[1])) % 2 == 0
    return np.where(tiles, a, b)


def crop_to_aspect(img: np.ndarray, aspect: float, cx: float = 0.5, cy: float = 0.5) -> np.ndarray:
    """Centre crop (height / width == ``aspect``) around the fractional point ``(cx, cy)``."""
    h, w = img.shape[:2]
    if h / w > aspect:
        nh = int(round(w * aspect))
        y0 = int(np.clip(cy * h - nh / 2, 0, h - nh))
        return img[y0:y0 + nh]
    nw = int(round(h / aspect))
    x0 = int(np.clip(cx * w - nw / 2, 0, w - nw))
    return img[:, x0:x0 + nw]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cut", type=Path, required=True)
    ap.add_argument("--refined", type=Path, default=Path("runs/physics_refined/generator.pt"))
    ap.add_argument("--frame", default="scan11:236", help="<scan>:<frame of the recording>")
    ap.add_argument("--volume", type=Path, default=CBCT)
    ap.add_argument("--labels", type=Path, default=LABELS)
    ap.add_argument("--sequences", type=Path, default=SEQUENCES)
    ap.add_argument("--fan", type=Path, default=FAN)
    ap.add_argument("--check", type=Path, default=Path("figures/renderer_eval/renderer_eval.npz"))
    ap.add_argument("--checked", default="physics-refined", help="the renderer of eval_renderer.py that is shown")
    ap.add_argument("--test", type=Path, default=Path("data/liver_seg/test"))
    ap.add_argument("--test-index", type=int, default=92)
    ap.add_argument("--out", type=Path, default=Path("docs/assets/pipeline"))
    args = ap.parse_args()

    volume, labels, fan = load_volume(args.volume), load_volume(args.labels), UsFan.load(args.fan)
    picture, pose = recorded_frame(args.frame, args.sequences)
    support = fan.support_mask()
    box = crop_box(support)
    aspect = (box[0].stop - box[0].start) / (box[1].stop - box[1].start)

    real = stretch(picture, support)
    cbct = cbct_on_us_grid(volume, pose, fan)
    phys_raw = render_display(cbct, fan)
    renders = [stretch(phys_raw, support), stretch(NeuralRenderer(args.cut, "cpu")(cbct), support),
               stretch(NeuralRenderer(args.refined, "cpu")(phys_raw), support)]
    col, b0, bw = np.indices(real.shape)[1], box[1].start, box[1].stop - box[1].start
    split = np.where(col < b0 + bw / 3, renders[0], np.where(col < b0 + 2 * bw / 3, renders[1], renders[2]))
    u, w = np.linspace(-62, 62, 373), np.linspace(-14, 112, 379)
    ct_x, liver_x = cross_section(volume, labels, pose, u, w)
    check = np.load(args.check)
    test_img = stretch(np.load(args.test / "images.npy", mmap_mode="r")[args.test_index] / 255.0, support)
    test_mask = smooth_mask(np.load(args.test / "masks.npy", mmap_mode="r")[args.test_index], 6) & support
    vox = volume.mm_to_voxel((pose[:3, 3] + 0.5 * fan.depth_mm * pose[:3, 2])[None])[0]
    ct_slice = crop_to_aspect(grey(volume.data[:, :, int(round(vox[2]))].T, volume.window), aspect)

    # ---- layout (inches): six equal panels, brackets above, two-line labels below ----------------
    apply_style()
    W = WIDTH["text"]
    n, gap, left = 6, 0.15, 0.01
    iw = (W - 2 * left - gap * (n - 1)) / n
    ih = iw * aspect
    top, label_h, loop_h = 0.3, 0.33, 0.24
    H = top + ih + label_h + loop_h
    fig = plt.figure(figsize=(W, H))

    def fx(x):
        return x / W

    def fy(y):
        return y / H

    y0 = loop_h + label_h
    xs = [left + i * (iw + gap) for i in range(n)]
    for i, ((title, cap, _), x) in enumerate(zip(CARDS, xs)):
        ax = fig.add_axes((fx(x), fy(y0), fx(iw), fy(ih)))
        ax.set_axis_off()
        if i == 0:                                           # CBCT slice + a real frame
            ax.imshow(ct_slice, cmap="gray", vmin=0, vmax=1, interpolation="lanczos")
            ins = fig.add_axes((fx(x + 0.5 * iw), fy(y0 + 0.012), fx(0.49 * iw), fy(0.49 * ih)))
            ins.imshow(real[box], cmap="gray", vmin=0, vmax=1)
            ins.set_xticks([]), ins.set_yticks([])
            for sp in ins.spines.values():
                sp.set_edgecolor("white")
                sp.set_linewidth(0.6)
        elif i == 1:                                         # CBCT / US checkerboard at the calibrated pose
            ax.imshow(checkerboard(cbct, real)[box], cmap="gray", vmin=0, vmax=1)
        elif i == 2:                                         # physics | CUT | physics-refined
            ax.imshow(split[box], cmap="gray", vmin=0, vmax=1)
            for t in (1, 2):
                ax.axvline((box[1].stop - box[1].start) * t / 3, color="white", lw=0.5)
        elif i == 3:                                         # tilted planes at one contact point
            ax.imshow(grey(ct_x, volume.window), cmap="gray", vmin=0, vmax=1, extent=(u[0], u[-1], w[-1], w[0]), interpolation="lanczos")
            for a in TILTS + (0,):
                d = np.array([-np.sin(np.deg2rad(a)), np.cos(np.deg2rad(a))]) * fan.depth_mm
                ax.plot([0, d[0]], [0, d[1]], color=TILT_COLORS.get(a, "white"), lw=1.1 if a else 1.4)
            ax.add_patch(Rectangle((-6, -11), 12, 11, facecolor="#2b2f38", edgecolor="white", lw=0.4))
            ax.set_xlim(u[0], u[-1])
            ax.set_ylim(w[-1], w[0])
            ax.set_aspect("auto")
        elif i == 4:                                         # the anatomy of the right frame, and of a wrong one
            ax.set_axis_on()
            bins = np.linspace(-0.8, 0.9, 30)
            ax.hist(check[f"{args.checked}|other"], bins=bins, density=True, color="#c8cbd0", lw=0)
            ax.hist(check[f"{args.checked}|own"], bins=bins, density=True, histtype="step", color=C["ours"], lw=1.0)
            ax.axvline(0, color=INK, lw=0.4)
            ax.set_xticks([]), ax.set_yticks([])
            ax.grid(False)
            for side, sp in ax.spines.items():
                sp.set_visible(side == "bottom")
                sp.set_linewidth(0.5)
        else:                                                # a real test frame and its liver label
            ax.imshow(overlay(test_img, test_mask, C["cyan"])[box[0], box[1]])
            ax.contour(gaussian_filter(test_mask[box].astype(float), 2), [0.5], colors=[C["cyan"]], linewidths=0.6)
        fig.text(fx(x + iw / 2), fy(y0 - 0.07), f"({i + 1}) {title}", ha="center", va="top",
                 fontsize=TYPE["small"], color=INK)
        fig.text(fx(x + iw / 2), fy(y0 - 0.2), cap, ha="center", va="top", fontsize=TYPE["tiny"], color=MUTED)
        if i < n - 1:
            fig.add_artist(FancyArrowPatch((fx(x + iw + 0.025), fy(y0 + ih / 2)), (fx(x + iw + gap - 0.025),
                                           fy(y0 + ih / 2)), transform=fig.transFigure, arrowstyle="-|>",
                                           mutation_scale=6, lw=0.6, color=INK))

    # brackets for the three phases
    for (label, _, _, _), (a, b) in zip(ZONES, ((0, 1), (2, 3), (4, 5))):
        xa, xb, yb = xs[a] + 0.02, xs[b] + iw - 0.02, y0 + ih + 0.09
        fig.add_artist(plt.Line2D([fx(xa), fx(xb)], [fy(yb)] * 2, color=INK, lw=0.5))
        for xe in (xa, xb):
            fig.add_artist(plt.Line2D([fx(xe)] * 2, [fy(yb - 0.04), fy(yb)], color=INK, lw=0.5))
        fig.text(fx((xa + xb) / 2), fy(yb + 0.04), label, ha="center", va="bottom", fontsize=TYPE["small"],
                 color=INK)

    # feedback: from the real-data test back to the simulator
    yl = 0.06
    xa, xb = xs[0] + iw / 2, xs[5] + iw / 2
    for (p0, p1, style) in (((xb, y0 - 0.34), (xb, yl), "-"), ((xb, yl), (xa, yl), "-"),
                            ((xa, yl), (xa, y0 - 0.34), "-|>")):
        fig.add_artist(FancyArrowPatch((fx(p0[0]), fy(p0[1])), (fx(p1[0]), fy(p1[1])), transform=fig.transFigure,
                                       arrowstyle=style, mutation_scale=6, lw=0.5, color="#8a909b",
                                       linestyle=(0, (2.5, 2))))
    fig.text(0.5, fy(yl + 0.04), "what the checks and the real-data test find goes back into the simulator",
             ha="center", va="bottom", fontsize=TYPE["tiny"], color=MUTED)
    save(fig, args.out)
    print(f"wrote {args.out}.pdf / .png")


if __name__ == "__main__":
    main()
