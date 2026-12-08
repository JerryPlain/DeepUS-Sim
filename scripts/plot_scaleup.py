#!/usr/bin/env python
"""The scale-up figure of the README: why registered real frames let the simulator multiply data.

    1 one registered real frame: the US image and its pose in the CBCT
    2 the same contact point in the simulator, as a cross-section through the CBCT across the probe:
      the real imaging plane and the tilted planes that the simulator can cut there
    3 the simulated US of some of those planes, each with its liver label from the CBCT
    4 the funnel from 15 real sweeps to the generated set

    python scripts/plot_scaleup.py --cut runs/cut_paired/generator.pt --out docs/assets/scaleup

The share of candidate poses that stay inside the CBCT is cached in ``--cache`` (about a minute).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyArrowPatch, Rectangle
from scipy.ndimage import gaussian_filter, map_coordinates

from _common import CBCT, FAN, LABELS, LC2_DIR, SEQUENCES, lc2_path
from deepussim.calib import UsFan
from deepussim.data import load_sequence, load_volume, natural_key
from deepussim.labels import LIVER
from deepussim.lc2 import load_registration
from deepussim.reslice import cbct_on_us_grid, fraction_inside, labels_on_us_grid, reslice_polar
from deepussim.trajectory import TiltConfig, resample_poses, tilt_pose
from deepussim.viz.style import TYPE, WIDTH, C, apply_style, save

BOLD = FontProperties(fname=str(Path(mpl.get_data_path()) / "fonts" / "ttf" / "cmb10.ttf"))
INK, MUTED = "#1f2430", "#5b6270"
TILTS = (-24, -16, -8, 8, 16, 24)
SHOW = (-16, 8, 16, 24)                       # tilts whose simulated US is shown in step 3
#: one readable colour per tilt (negative: blues, positive: reds); the real plane is white
TILT_COLORS = {-24: "#1f4e99", -16: "#3d6fc4", -8: "#6b93d6", 8: "#d9774a", 16: "#c4522a", 24: "#97321a"}


def tilt_color(a: float):
    return TILT_COLORS.get(int(a), "white")


def crop_box(mask: np.ndarray, pad: int = 2):
    rows, cols = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
    return slice(max(rows[0] - pad, 0), rows[-1] + pad + 1), slice(max(cols[0] - pad, 0), cols[-1] + pad + 1)


def stretch(img: np.ndarray, support: np.ndarray) -> np.ndarray:
    top = np.percentile(img[support], 99.5)
    return np.clip(img / max(top, 1e-6), 0, 1) * support


def renderable_share(args) -> tuple[int, int]:
    """``(candidates, inside)``: tilted candidate poses and those with >= 90 % of the fan in the CBCT."""
    if args.cache.exists():
        d = json.loads(args.cache.read_text())
        return d["candidates"], d["inside"]
    volume, geom = load_volume(args.volume), UsFan.load(args.fan).to_probe_geometry(n_ax=96, n_lat=48)
    cfg = TiltConfig()
    files = sorted(args.lc2_dir.glob("scan*.npz"), key=natural_key)
    cand = [tilt_pose(p, la, el) for f in files for la in cfg.lat_tilts_deg for el in cfg.elev_tilts_deg
            for p in resample_poses(load_registration(f)["refined_poses"], cfg.per_line)]
    inside = sum(fraction_inside(reslice_polar(volume, p, geom)) >= cfg.min_inside for p in cand)
    args.cache.parent.mkdir(parents=True, exist_ok=True)
    args.cache.write_text(json.dumps({"candidates": len(cand), "inside": int(inside)}) + "\n")
    return len(cand), int(inside)


def cross_section(volume, labels, pose, u, w):
    """CBCT and liver on the plane through the probe face spanned by the probe's y and z (beam) axes."""
    U, Wd = np.meshgrid(u, w)
    pts = (pose[:3, 3] + U[..., None] * pose[:3, 1] + Wd[..., None] * pose[:3, 2]).reshape(-1, 3)
    ct = map_coordinates(volume.data.astype(np.float32), volume.mm_to_voxel(pts).T, order=1,
                         cval=float(volume.data.min())).reshape(U.shape)
    liver = map_coordinates(labels.data, labels.mm_to_voxel(pts).T, order=0).reshape(U.shape) == LIVER
    return ct, liver


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cut", type=Path, required=True)
    ap.add_argument("--frame", default="scan1:3", help="<scan>:<registered idx>")
    ap.add_argument("--volume", type=Path, default=CBCT)
    ap.add_argument("--labels", type=Path, default=LABELS)
    ap.add_argument("--sequences", type=Path, default=SEQUENCES)
    ap.add_argument("--lc2-dir", type=Path, default=LC2_DIR)
    ap.add_argument("--fan", type=Path, default=FAN)
    ap.add_argument("--trajectory", type=Path, default=Path("data/trajectories/tilt.npz"))
    ap.add_argument("--cache", type=Path, default=Path("figures/scaleup/candidates.json"))
    ap.add_argument("--out", type=Path, default=Path("docs/assets/scaleup"))
    args = ap.parse_args()

    from deepussim.render.neural import NeuralRenderer

    volume, labels, fan = load_volume(args.volume), load_volume(args.labels), UsFan.load(args.fan)
    support = fan.support_mask()
    box = crop_box(support)
    name, k = args.frame.split(":")
    reg = load_registration(lc2_path(args.lc2_dir, name))
    pose = reg["refined_poses"][int(k)]
    real = stretch(load_sequence(args.sequences / f"{name}.npz").images[int(reg["indices"][int(k)])] / 255.0,
                   support)
    cut = NeuralRenderer(args.cut, "cpu")
    views = {}
    for a in SHOW:
        q = tilt_pose(pose, a, 0.0)
        liver = gaussian_filter((labels_on_us_grid(labels, q, fan) == LIVER).astype(float), 5) > 0.5
        views[a] = (stretch(cut(cbct_on_us_grid(volume, q, fan)), support), liver & support)
    u, w = np.linspace(-80, 80, 481), np.linspace(-22, 128, 451)
    ct, liver_x = cross_section(volume, labels, pose, u, w)
    n_cand, n_inside = renderable_share(args)
    n_kept = len(np.load(args.trajectory)["poses_cbct_mm"])

    apply_style()
    W = WIDTH["text"]
    img_aspect = (box[0].stop - box[0].start) / (box[1].stop - box[1].start)
    left = 0.01
    wa = 1.72                                                   # (a) the real frame
    tw = 1.14                                                   # (c) one tile
    ha_ = wa * img_aspect
    th = tw * img_aspect
    hc = 2 * th + 0.22                                          # two tile rows with their headers
    hb = hc - 0.2                                               # (b) the cross-section, true aspect
    wb = hb * (u[-1] - u[0]) / (w[-1] - w[0])
    gap = (W - 2 * left - wa - wb - 2 * tw - 0.08) / 2
    cap, top = 0.36, 0.14
    H = cap + max(hb + 0.2, hc) + top
    fig = plt.figure(figsize=(W, H))

    def fx(x):
        return x / W

    def fy(y):
        return y / H

    xa, xb = left, left + wa + gap
    xc = xb + wb + gap
    base = cap

    # (a) the registered real frame
    ax = fig.add_axes((fx(xa), fy(base + (hc - ha_) / 2), fx(wa), fy(ha_)))
    ax.imshow(real[box], cmap="gray", vmin=0, vmax=1, interpolation="lanczos")
    ax.set_axis_off()

    # (b) cross-section through the CBCT across the probe, with the imaging planes
    ax = fig.add_axes((fx(xb), fy(base + 0.2), fx(wb), fy(hb)))
    show = np.clip((ct - 15000) / (27000 - 15000), 0, 1)
    ax.imshow(show, cmap="gray", extent=(u[0], u[-1], w[-1], w[0]), vmin=0, vmax=1, interpolation="lanczos")
    tint = np.zeros((*liver_x.shape, 4))
    tint[liver_x] = (*mpl.colors.to_rgb(C["cyan"]), 0.22)
    ax.imshow(tint, extent=(u[0], u[-1], w[-1], w[0]), interpolation="nearest")
    ax.contour(u, w, gaussian_filter(liver_x.astype(float), 3), [0.5], colors=[C["cyan"]], linewidths=0.6)
    for a in TILTS + (0,):
        d = np.array([-np.sin(np.deg2rad(a)), np.cos(np.deg2rad(a))]) * fan.depth_mm
        ax.plot([0, d[0]], [0, d[1]], color=tilt_color(a), lw=1.6 if a == 0 else 1.2, solid_capstyle="round",
                zorder=4)
        tx = -np.tan(np.deg2rad(a)) * (w[-1] + 6)
        ax.text(tx, w[-1] + 5, "real" if a == 0 else rf"${a:+d}^\circ$", ha="center", va="top",
                fontsize=TYPE["tiny"] - 0.5, color=tilt_color(a) if a else INK, clip_on=False)
    ax.add_patch(Rectangle((-7, -13), 14, 13, facecolor="#2b2f38", edgecolor="white", lw=0.5, zorder=6))
    ax.set_xlim(u[0], u[-1])
    ax.set_ylim(w[-1], w[0])
    ax.set_axis_off()

    # (c) simulated views of four of those planes, with their liver labels
    for i, a in enumerate(SHOW):
        r, c = divmod(i, 2)
        x = xc + c * (tw + 0.08)
        y = base + (1 - r) * (th + 0.22)
        ax = fig.add_axes((fx(x), fy(y), fx(tw), fy(th)))
        img, liver = views[a]
        rgb = np.repeat(img[..., None], 3, axis=2)
        rgb[liver] = 0.72 * rgb[liver] + 0.28 * np.asarray(mpl.colors.to_rgb(C["cyan"]))
        ax.imshow(rgb[box[0], box[1]], interpolation="lanczos")
        if liver.any():
            ax.contour(gaussian_filter(liver[box].astype(float), 2), [0.5], colors=[C["cyan"]], linewidths=0.6)
        ax.set_axis_off()
        fig.text(fx(x + tw / 2), fy(y + th + 0.04), rf"${a:+d}^\circ$", ha="center", va="bottom",
                 fontsize=TYPE["tiny"], color=tilt_color(a))

    # arrows and captions
    for x0, x1 in ((xa + wa, xb), (xb + wb, xc)):
        fig.add_artist(FancyArrowPatch((fx(x0 + 0.04), fy(base + hc / 2)), (fx(x1 - 0.04), fy(base + hc / 2)),
                                       transform=fig.transFigure, arrowstyle="-|>", mutation_scale=7, lw=0.7,
                                       color=INK))
    for x, wd, head, sub in ((xa, wa, "(a) a registered real frame", "one of 150, from 15 robotic sweeps"),
                             (xb, wb, "(b) new imaging planes at its contact point",
                              "cross-section through the CBCT across the probe; cyan: liver"),
                             (xc, 2 * tw + 0.08, "(c) the simulated views",
                              "each with its liver label from the CBCT, no annotation")):
        fig.text(fx(x + wd / 2), fy(cap - 0.1), head, ha="center", va="top", fontsize=TYPE["small"], color=INK)
        fig.text(fx(x + wd / 2), fy(cap - 0.23), sub, ha="center", va="top", fontsize=TYPE["tiny"], color=MUTED)
    save(fig, args.out)
    print(f"wrote {args.out}.pdf / .png  ({n_cand} candidates, {n_inside} inside, {n_kept} kept)")


if __name__ == "__main__":
    main()
