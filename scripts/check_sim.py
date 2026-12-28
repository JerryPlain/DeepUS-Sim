#!/usr/bin/env python
"""Check the simulated scan: does the probe press as asked, and does it get to where the real one was?

    python scripts/check_sim.py                                              # a box, the first run compiles for a minute
    python scripts/check_sim.py --mesh data/cbct/phantom_surface.stl         # the phantom, at recorded poses

The second form drives the simulated arm to two recorded frames of every sweep and presses with 5 N. The probe should
come to rest within a few millimetres of the recorded pose, its face at the skin.
"""
from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np

from _common import CBCT, sequence_paths
from deepussim.calib import T_WORLD_FROM_CBCT, Rig
from deepussim.calib.skin import skin_depths
from deepussim.data import load_sequence, load_volume
from deepussim.geometry import invert, mat_to_quat, meters_to_mm, mm_to_meters, pose_from_pos_quat
from deepussim.scaleup import pose_convergence
from deepussim.sim import SceneConfig, UltrasoundScene, outer_surface


def on_a_box(backend: str) -> None:
    scene = UltrasoundScene(SceneConfig(backend=backend, phantom_pos=(0.45, 0.0, 0.04))).build()   # its top: z = 0.08 m
    scene.reset()
    down = [0.0, 1.0, 0.0, 0.0]                                   # probe axis pointing down
    force = scene.servo_to_force(pose_from_pos_quat([0.45, 0.0, 0.08], down), target_n=5.0)
    pose = scene.probe_pose()
    print(f"contact force |f| = {force:.2f} N   in contact: {scene.in_contact(0.5)}")
    print(f"probe position (m) {np.round(pose[:3, 3], 4)}   quat {np.round(mat_to_quat(pose[:3, :3]), 3)}")


def on_the_phantom(mesh: Path, backend: str, per_sweep: int) -> None:
    volume, T = load_volume(CBCT), T_WORLD_FROM_CBCT
    with tempfile.TemporaryDirectory() as tmp:
        scene = UltrasoundScene(SceneConfig(
            backend=backend, phantom_mesh=str(outer_surface(mesh, 20_000, tmp)), phantom_pos=tuple(T[:3, 3]),
            phantom_quat=tuple(mat_to_quat(T[:3, :3])))).build()
    scene.reset()
    rows = []
    for path in sequence_paths():
        seq = load_sequence(path)
        at = seq.contact_indices[np.linspace(0, len(seq.contact_indices) - 1, per_sweep + 2).round().astype(int)[1:-1]]
        for i, pose in zip(at, Rig().poses_cbct(seq.poses[at])):
            force = scene.servo_to_force(T @ mm_to_meters(pose), target_n=5.0)
            got = scene.probe_pose()
            depth = skin_depths(volume, np.stack([meters_to_mm(invert(T) @ got), pose]))
            rows.append((force, *pose_convergence(T @ mm_to_meters(pose), got), *depth))
            print(f"{path.stem}:{seq.recorded_index[i]:<5d}" + "{:5.1f} N   {:5.1f} mm sideways   {:5.1f} mm along the beam   "
                  "{:4.1f} deg   face {:5.1f} mm under the skin (recorded {:5.1f})".format(*rows[-1]), flush=True)
    print("median      " + "{:5.1f} N   {:5.1f} mm sideways   {:5.1f} mm along the beam   {:4.1f} deg   face {:5.1f} mm under "
          "the skin (recorded {:5.1f})".format(*np.nanmedian(rows, axis=0)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mesh", type=Path, help="phantom surface STL in CBCT mm; a box if left out")
    ap.add_argument("--per-sweep", type=int, default=2, help="recorded frames of every sweep")
    ap.add_argument("--backend", choices=("cpu", "gpu"), default="gpu")
    args = ap.parse_args()
    if args.mesh is None:
        on_a_box(args.backend)
    else:
        on_the_phantom(args.mesh, args.backend, args.per_sweep)


if __name__ == "__main__":
    main()
