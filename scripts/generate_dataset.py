#!/usr/bin/env python
"""Generate an aligned (US image, pose, anatomy mask [, contact force]) dataset at scale.

    # geometry only (CPU): render the novel tilt poses with the physics model
    python scripts/generate_dataset.py --renderer physics --out data/dataset/physics

    # with the learned renderer
    python scripts/generate_dataset.py --renderer cut --ckpt runs/cut_paired/generator.pt \\
        --out data/dataset/cut

    # with physics (GPU, Genesis): the FR3 drives to every pose and force-servos to ~5 N;
    # only poses that are reached AND in contact are written, at the achieved pose
    python scripts/generate_dataset.py --renderer physics --sim \\
        --mesh data/cbct/phantom_surface.stl --out data/dataset/physics_sim

Poses come from a trajectory archive (``poses_cbct_mm``, e.g. ``generate_trajectories.py``).
Each sample stores ``image``, ``pose`` (T_cbct_from_probe, mm), ``mask`` (label ids) and, with
``--sim``, ``force`` (N).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from _common import CBCT, DATA, FAN, LABELS, TRAJECTORY
from deepussim.calib import T_WORLD_FROM_CBCT, UsFan
from deepussim.data import load_volume
from deepussim.geometry import mat_to_quat
from deepussim.render.physics import render_display
from deepussim.scaleup import generate_dataset


def make_renderer(name: str, ckpt: Path | None, depth_mm: float, support: np.ndarray):
    if name == "physics":
        return lambda sector: render_display(sector, depth_mm, support=support)
    from deepussim.render.neural import NeuralRenderer

    net = NeuralRenderer(ckpt)
    if name == "cut":
        return net
    return lambda sector: net(render_display(sector, depth_mm, support=support))   # physics-refined


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trajectory", type=Path, default=TRAJECTORY)
    ap.add_argument("--renderer", choices=("physics", "cut", "physics-refined"), default="physics")
    ap.add_argument("--ckpt", type=Path)
    ap.add_argument("--volume", type=Path, default=CBCT)
    ap.add_argument("--labels", type=Path, default=LABELS)
    ap.add_argument("--fan", type=Path, default=FAN)
    ap.add_argument("--depth-mm", type=float, default=93.0)
    ap.add_argument("--n", type=int, default=None, help="use at most n poses")
    ap.add_argument("--out", type=Path, default=DATA / "dataset")
    sim = ap.add_argument_group("physics simulation (Genesis)")
    sim.add_argument("--sim", action="store_true")
    sim.add_argument("--mesh", type=Path, help="phantom surface STL in CBCT mm")
    sim.add_argument("--force-n", type=float, default=5.0)
    sim.add_argument("--viewer", action="store_true")
    args = ap.parse_args()
    if args.renderer != "physics" and args.ckpt is None:
        ap.error(f"--renderer {args.renderer} needs --ckpt")

    poses = np.load(args.trajectory)["poses_cbct_mm"][: args.n]
    volume, labels, fan = load_volume(args.volume), load_volume(args.labels), UsFan.load(args.fan)

    scene = None
    if args.sim:
        if args.mesh is None:
            ap.error("--sim needs --mesh")
        from deepussim.sim import SceneConfig, UltrasoundScene

        T = T_WORLD_FROM_CBCT          # the phantom sits where the reslicer assumes it is
        scene = UltrasoundScene(SceneConfig(
            phantom_mesh=str(args.mesh), phantom_pos=tuple(T[:3, 3]),
            phantom_quat=tuple(mat_to_quat(T[:3, :3])), show_viewer=args.viewer)).build()
        scene.reset()

    counts = generate_dataset(args.out, volume, poses, fan,
                              make_renderer(args.renderer, args.ckpt, args.depth_mm, fan.support_mask()),
                              labels=labels, scene=scene, force_target_n=args.force_n,
                              meta={"renderer": args.renderer, "trajectory": str(args.trajectory)})
    print(counts)


if __name__ == "__main__":
    main()
