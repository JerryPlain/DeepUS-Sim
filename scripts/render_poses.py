#!/usr/bin/env python
"""Render pseudo-US at arbitrary probe poses (e.g. the novel tilt trajectories).

    python scripts/render_poses.py --renderer cut --ckpt runs/cut/generator.pt
    python scripts/render_poses.py --renderer physics
    python scripts/render_poses.py --renderer physics-refined --ckpt runs/physics_refined/generator.pt

Renderers (all on the real US display grid):
  cut              CBCT cut --G--> US
  physics          CBCT cut --bmode--> US
  physics-refined  CBCT cut --bmode--> physics US --G--> US

Writes ``<out>/rendered_us.npz`` (``generated_us`` in [0, 1], ``cbct_sector``,
``poses_cbct_mm`` + trajectory metadata) and a preview figure.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from _common import CBCT, DATA, FAN, TRAJECTORY, write_json
from deepussim.calib import UsFan
from deepussim.data import load_volume
from deepussim.render.physics import render_display
from deepussim.reslice import cbct_on_us_grid


def preview(path: Path, sources: np.ndarray, gen: np.ndarray, n: int = 6) -> None:
    from deepussim.viz.style import figure, save

    idx = np.linspace(0, len(gen) - 1, min(n, len(gen)), dtype=int)
    fig, axes = figure(ncols=len(idx), nrows=2, width="text", height=2.4)
    for c, i in enumerate(idx):
        for r, img in enumerate((sources[i], gen[i])):
            axes[r, c].imshow(img, cmap="gray", vmin=0, vmax=1)
            axes[r, c].axis("off")
    axes[0, 0].set_title("renderer input", loc="left")
    axes[1, 0].set_title("generated US", loc="left")
    save(fig, path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--renderer", choices=("cut", "physics", "physics-refined"), required=True)
    ap.add_argument("--ckpt", type=Path, help="generator.pt (cut / physics-refined)")
    ap.add_argument("--trajectory", type=Path, default=TRAJECTORY)
    ap.add_argument("--volume", type=Path, default=CBCT)
    ap.add_argument("--fan", type=Path, default=FAN)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--max-poses", type=int, default=None)
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()
    if args.renderer != "physics" and args.ckpt is None:
        ap.error(f"--renderer {args.renderer} needs --ckpt")
    out = args.out or DATA / "rendered" / args.renderer

    traj = np.load(args.trajectory, allow_pickle=True)
    poses = traj["poses_cbct_mm"][: args.max_poses]
    volume, fan = load_volume(args.volume), UsFan.load(args.fan)
    with ThreadPoolExecutor(args.jobs) as pool:
        cbct = np.stack(list(pool.map(lambda p: cbct_on_us_grid(volume, p, fan), poses)))
        source = cbct
        if args.renderer in ("physics", "physics-refined"):
            source = np.stack(list(pool.map(lambda c: render_display(c, fan), cbct))).astype(np.float32)
    print(f"cut the CBCT at {len(cbct)} poses")
    gen = source
    if args.renderer in ("cut", "physics-refined"):
        from deepussim.render.neural import NeuralRenderer

        gen = NeuralRenderer(args.ckpt, args.device).render_batch(source, log=print)
    gen = gen * fan.support_mask()

    meta = {k: traj[k][: len(poses)] for k in ("trajectory_id", "inside_ratio", "beam_novelty_deg",
                                               "content_novelty") if k in traj.files}
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "rendered_us.npz", generated_us=gen.astype(np.float32),
                        cbct_sector=cbct, source=source, poses_cbct_mm=poses, **meta)
    write_json(out / "render_info.json", {"renderer": args.renderer, "ckpt": args.ckpt,
                                          "trajectory": args.trajectory, "n": len(gen)})
    preview(out / "preview", source, gen)
    print(f"wrote {out / 'rendered_us.npz'}")


if __name__ == "__main__":
    main()
