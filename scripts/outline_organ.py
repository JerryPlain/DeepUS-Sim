#!/usr/bin/env python
"""Outline one organ in the CBCT from hand-placed seeds: the label that is projected onto the ultrasound.

    python scripts/outline_organ.py --seeds configs/liver_seeds.json --out data/cbct/liver.nrrd

General segmentation networks are trained on patients. On our phantom, TotalSegmentator called the left half of the liver
"heart" and gave the name "liver" to three litres of filling gel, kidney and spine. So check every label by eye, and where
it is wrong, outline the organ here: the seed file holds small balls ``[x, y, z, radius]`` (CBCT mm), some inside the
organ, some in what surrounds it. A random walker (Grady, 2006) decides for every other voxel which seeds it reaches more
easily without crossing an edge of the grey values. Vessels inside the organ belong to it.

Writes the label (``id`` of the seed file) on the grid of the CBCT and ``<out>.jpg``, the outline on slices, to be looked at.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_erosion, binary_fill_holes, gaussian_filter, label, map_coordinates

from _common import CBCT, DATA, ROOT
from deepussim.data import Volume, load_volume, save_volume
from deepussim.reslice import grey


def balls(seeds: list, volume: Volume, lo: np.ndarray, step: int, shape: tuple) -> np.ndarray:
    """Union of the balls ``[x, y, z, radius]`` on the coarse grid that starts at voxel ``lo``."""
    out = np.zeros(shape, bool)
    grid = np.stack(np.meshgrid(*(np.arange(n) for n in shape), indexing="ij"), -1)
    mm = volume.voxel_to_mm((grid * step + lo).reshape(-1, 3)).reshape(*shape, 3)
    for x, y, z, radius in seeds:
        out |= np.sum((mm - (x, y, z)) ** 2, axis=-1) <= radius ** 2
    return out


def outline(volume: Volume, seeds: dict, step: int = 2, beta: float = 1500.0) -> np.ndarray:
    """Boolean mask of the organ on the grid of ``volume``."""
    from skimage.segmentation import random_walker

    corners = volume.mm_to_voxel(np.array([[seeds["box"][i][a] for i, a in enumerate(c)] for c in np.ndindex(2, 2, 2)]))
    lo = np.clip(np.floor(corners.min(0)).astype(int), 0, np.array(volume.shape) - 1)
    hi = np.clip(np.ceil(corners.max(0)).astype(int), 0, np.array(volume.shape) - 1)
    part = tuple(slice(a, b + 1, step) for a, b in zip(lo, hi))
    values = grey(gaussian_filter(volume.data.astype(np.float32), 1.0), volume.window)
    img = values[part]
    along = int(np.argmax(np.abs(volume.affine[2, :3])))                   # the voxel axis along the body
    body = np.moveaxis(volume.data > volume.skin_level, along, 0)          # its cross-sections, the lungs filled
    filled = np.stack([binary_fill_holes(section) for section in body])
    ring = np.ones((1, 3, 3), bool)
    wall = ~binary_erosion(filled, ring, iterations=int(round(seeds["wall_mm"] / volume.spacing[0])))
    wall = np.moveaxis(wall, 0, along)[part]

    marks = np.zeros(img.shape, np.int32)
    marks[wall | (img < 0.05) | (img > seeds["bone"])] = 2                 # the skin, air and bone
    marks[balls(seeds["outside"], volume, lo, step, img.shape)] = 2
    marks[balls(seeds["inside"], volume, lo, step, img.shape)] = 1
    # what bone and air do to the grey values is no edge of an organ: keep the range of soft tissue
    inside = random_walker(np.clip(img, 0.35, 0.80), marks, beta=beta, mode="cg_j", tol=1e-3, return_full_prob=True)[0]

    mask = np.zeros(volume.shape, bool)
    fine = tuple(slice(a, b + 1) for a, b in zip(lo, hi))
    at = np.meshgrid(*(np.arange(b - a + 1) / step for a, b in zip(lo, hi)), indexing="ij")
    mask[fine] = map_coordinates(inside.astype(np.float32), at, order=1, mode="nearest") > 0.5
    parts, _ = label(mask)
    mask = parts == 1 + np.argmax(np.bincount(parts.ravel())[1:])          # one piece
    return binary_fill_holes(mask) & (volume.data > volume.skin_level) & (values < seeds["bone"])


def look(volume: Volume, mask: np.ndarray, path: Path, slices: int = 18) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    axis = int(np.argmax(np.abs(volume.affine[2, :3])))
    img = np.moveaxis(grey(volume.data, volume.window), axis, 0)
    m = np.moveaxis(mask, axis, 0)
    used = np.flatnonzero(m.any((1, 2)))
    fig, axes = plt.subplots(3, slices // 3, figsize=(slices * 1.1, 8.4))
    for ax, s in zip(axes.flat, np.linspace(used[0] + 2, used[-1] - 2, slices).round().astype(int)):
        ax.imshow(img[s].T, cmap="gray", vmin=0.38, vmax=0.76)
        ax.contour(m[s].T, [0.5], colors=["#66CCEE"], linewidths=0.9)
        at = np.zeros(3)
        at[axis] = s
        ax.set_title(f"z = {volume.voxel_to_mm(at)[0][2]:.0f} mm", fontsize=9)
        ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--volume", type=Path, default=CBCT)
    ap.add_argument("--seeds", type=Path, default=ROOT / "configs" / "liver_seeds.json")
    ap.add_argument("--out", type=Path, default=DATA / "cbct" / "liver.nrrd")
    ap.add_argument("--beta", type=float, default=1500.0, help="how hard it is to cross an edge")
    args = ap.parse_args()

    volume, seeds = load_volume(args.volume), json.loads(args.seeds.read_text())
    mask = outline(volume, seeds, beta=args.beta)
    save_volume(args.out, Volume((mask * seeds["id"]).astype(np.uint8), volume.affine))
    look(volume, mask, args.out.with_suffix(".jpg"))
    g = grey(volume.data, volume.window)[mask]
    print(f"{seeds['organ']}: {mask.sum() * np.prod(volume.spacing) / 1e6:.2f} litres, grey value {np.median(g):.2f} "
          f"(middle 80 %: {np.percentile(g, 10):.2f} to {np.percentile(g, 90):.2f}) -> {args.out}")


if __name__ == "__main__":
    main()
