#!/usr/bin/env python
"""Smoke-test the Genesis scene (GPU): lower the probe onto a box phantom and read the force.

    python scripts/check_sim.py            # ~60 s of kernel compilation on the first run
"""
from __future__ import annotations

import numpy as np

from deepussim.geometry import mat_to_quat, pose_from_pos_quat
from deepussim.sim import SceneConfig, UltrasoundScene


def main() -> None:
    scene = UltrasoundScene(SceneConfig(phantom_pos=(0.45, 0.0, 0.04))).build()   # box top z = 0.08 m
    scene.reset()
    down = [0.0, 1.0, 0.0, 0.0]                                   # probe axis pointing down
    target = pose_from_pos_quat([0.45, 0.0, 0.08], down)
    force = scene.servo_to_force(target, target_n=5.0)
    pose = scene.probe_pose()
    print(f"contact force |f| = {force:.2f} N   in contact: {scene.in_contact(0.5)}")
    print(f"probe position (m) {np.round(pose[:3, 3], 4)}   quat {np.round(mat_to_quat(pose[:3, :3]), 3)}")


if __name__ == "__main__":
    main()
