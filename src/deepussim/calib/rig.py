"""The calibrated geometric chain of the robotic US rig.

A US pixel reaches the CBCT voxel it images through (read right to left)::

    p_cbct = T_cbct_from_world . T_world_from_ee(t) . T_ee_from_probe . T_probe_from_pixel . p_pixel
             \\__ PLACEMENT ___/   \\_ robot FK ___/   \\_ HAND-EYE __/   \\_ US fan (calib.fan) _/

Only two links are calibrated constants (both in **metres**):

* **HAND-EYE** ``T_EE_FROM_PROBE`` -- how the probe is mounted on the Franka flange:
  ``Rz(-45 deg)`` plus a 0.183 m stand-off along the flange axis.
* **PLACEMENT** ``T_WORLD_FROM_CBCT`` -- where the phantom's CBCT frame sits in the robot
  base frame, built in three steps:

  1. the measured robot<-phantom matrix, which lives in the CBCT *scanner* frame;
  2. the belly-up lie-down ``Rx(90 deg) . Rz(180 deg)`` (the real phantom lies on its back and
     the probe presses straight down onto the anterior surface);
  3. the **skin seat** ``SKIN_SEAT_MM``: with steps 1-2 alone every in-contact probe face lands
     ~101 mm *inside* the body, although the real probe was touching the skin. One translation
     along the beam puts the faces back on the skin (:mod:`deepussim.calib.seat`,
     ``scripts/seat_on_skin.py``); it raises LC2 on every sweep tested.

The remaining residual (a few mm to ~1 cm) is removed per sweep by LC2 (:mod:`deepussim.lc2`).

Frames: ``world == robot base``; ``cbct == phantom`` (the CBCT is rigidly attached to it). The
CBCT frame is DICOM-LPS millimetres; poses handed to the reslicer are ``T_cbct_from_probe``
in **millimetres**.
"""
from __future__ import annotations

import numpy as np

from ..geometry import compose, invert, make_transform, meters_to_mm, rot_x, rot_z, translation

#: US display pixel size (mm/px), from the scanner calibration.
US_SPACING_MM = 0.166112957

#: Probe -> flange (hand-eye), metres.
T_EE_FROM_PROBE = make_transform(rot_z(-np.pi / 4.0), [0.0, 0.0, 0.183])

#: Measured phantom -> robot base (scanner frame), 2026-06-12 collection, metres.
T_ROBOT_FROM_PHANTOM = np.array([
    [-0.9988805840248178, -0.029483337597067026, -0.03699069697069639, 0.5445375623840216],
    [0.029688116851141373, -0.9995467109497567, -0.004998834600006676, 0.3551386900786097],
    [-0.03682654716469477, -0.006091422958769326, 0.9993031071653204, 0.31561909434512403],
    [0.0, 0.0, 0.0, 1.0],
])

#: Belly-up lie-down: tip the phantom off its end (Rx 90) and flip it belly-up (Rz 180).
LIE_DOWN = make_transform(rot_x(np.pi / 2.0) @ rot_z(np.pi), [0.0, 0.0, 0.0])

#: Measured placement + lie-down, before the skin seat (probe faces ~101 mm inside the body).
T_WORLD_FROM_CBCT_MEASURED = compose(T_ROBOT_FROM_PHANTOM, LIE_DOWN)

#: Skin seat in the CBCT frame (mm), measured by ``scripts/seat_on_skin.py`` over 557 contact
#: frames of the 15 sweeps: median skin depth 101.0 mm (IQR 98.5-104.0), along the mean beam.
SKIN_SEAT_MM = np.array([13.0494, 98.9589, 15.4223])

#: CBCT (DICOM-LPS, metres) -> robot base. The placement every reslice uses.
T_WORLD_FROM_CBCT = compose(T_WORLD_FROM_CBCT_MEASURED, translation(SKIN_SEAT_MM / 1000.0))


def probe_pose_world(T_world_from_ee: np.ndarray) -> np.ndarray:
    """Probe pose in the robot base frame (m) from a flange pose (m)."""
    return compose(T_world_from_ee, T_EE_FROM_PROBE)


def probe_pose_cbct(T_world_from_ee: np.ndarray,
                    T_world_from_cbct: np.ndarray = T_WORLD_FROM_CBCT) -> np.ndarray:
    """``T_cbct_from_probe`` in **mm** from a recorded flange pose (m) -- the reslice input."""
    return meters_to_mm(invert(T_world_from_cbct) @ probe_pose_world(T_world_from_ee))


def sequence_probe_poses_cbct(ee_poses: np.ndarray,
                              T_world_from_cbct: np.ndarray = T_WORLD_FROM_CBCT) -> np.ndarray:
    """Vectorised :func:`probe_pose_cbct` over an ``(N, 4, 4)`` stack of flange poses."""
    return np.stack([probe_pose_cbct(T, T_world_from_cbct) for T in np.asarray(ee_poses)])
