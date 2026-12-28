"""The calibrated geometric chain of the robotic US rig.

A US pixel reaches the CBCT voxel it images through (read right to left)::

    p_cbct = T_cbct_from_world . T_world_from_ee(t - DELAY) . T_ee_from_probe . T_probe_from_pixel . p_pixel
             \\__ PLACEMENT ___/   \\______ recorded _______/   \\__ MOUNT ___/   \\_ US fan (calib.fan) _/

``scripts/calibrate_rig.py`` finds the three calibrated links together, from all sweeps at once
(:mod:`deepussim.calib.joint`):

* **MOUNT** ``T_EE_FROM_PROBE`` -- how the probe sits on the frame that the robot records. That frame is the Franka
  *hand* frame, which already lies 103.4 mm in front of the bare flange (``T_FLANGE_FROM_EE``): a mount length
  measured from the flange must not be added to it a second time.
* **PLACEMENT** ``T_WORLD_FROM_CBCT`` -- where the phantom's CBCT frame sits in the robot base frame: the measured
  robot<-phantom matrix (it lives in the CBCT *scanner* frame), the belly-up lie-down ``Rx(90 deg) . Rz(180 deg)``
  (the phantom lies on its back), and a correction of a few millimetres.
* **DELAY** ``IMAGE_DELAY_S`` -- a picture is stamped when the computer receives it, half a second after the probe
  took it. :func:`deepussim.data.load_sequence` looks the pose up at the earlier time.

One set of numbers holds for every sweep. Do not refine single sweeps with LC2 afterwards: that raises LC2 and pulls
the picture off the anatomy. ``scripts/check_calibration.py`` measures how well the chain fits.

Frames: ``world == robot base``; ``cbct == phantom`` (the CBCT is rigidly attached to it). The
CBCT frame is DICOM-LPS millimetres; poses handed to the reslicer are ``T_cbct_from_probe``
in **millimetres**.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..geometry import (
    compose,
    invert,
    make_transform,
    meters_to_mm,
    rot_x,
    rot_y,
    rot_z,
    translation,
)

#: US display pixel size (mm/px), from the scanner calibration.
US_SPACING_MM = 0.166112957

#: The recorded frame (Franka hand) in the flange frame, metres: the manufacturer's Rz(-45 deg) and 103.4 mm.
T_FLANGE_FROM_EE = make_transform(rot_z(-np.pi / 4.0), [0.0, 0.0, 0.1034])

# ---- the joint calibration of the 2026-06-12 session: 13 numbers for all 15 sweeps ----------------------------
#: the probe in the recorded frame: two tilts and the turn about the beam (degrees), x, y, z (mm)
MOUNT = (-3.47, -0.87, 133.01, -3.58, 7.99, 81.23)
#: the correction of the measured phantom pose: turns about its middle (degrees), shift (mm)
PHANTOM = (-0.26, -1.54, 0.98, 5.70, 1.05, 3.35)
PHANTOM_MIDDLE_M = (0.53687, 0.39245, 0.29916)
#: a picture is stamped this much later than it was taken (s)
IMAGE_DELAY_S = 0.500


def _pose(numbers) -> np.ndarray:
    """``(rx, ry, rz in degrees, x, y, z in mm)`` as a transform in metres."""
    rx, ry, rz = np.deg2rad(numbers[:3])
    return make_transform(rot_z(rz) @ rot_y(ry) @ rot_x(rx), np.asarray(numbers[3:], float) / 1000.0)


#: Probe -> recorded frame, metres.
T_EE_FROM_PROBE = _pose(MOUNT)

#: Measured phantom -> robot base (scanner frame), 2026-06-12 collection, metres.
T_ROBOT_FROM_PHANTOM = np.array([
    [-0.9988805840248178, -0.029483337597067026, -0.03699069697069639, 0.5445375623840216],
    [0.029688116851141373, -0.9995467109497567, -0.004998834600006676, 0.3551386900786097],
    [-0.03682654716469477, -0.006091422958769326, 0.9993031071653204, 0.31561909434512403],
    [0.0, 0.0, 0.0, 1.0],
])

#: Belly-up lie-down: tip the phantom off its end (Rx 90) and flip it belly-up (Rz 180).
LIE_DOWN = make_transform(rot_x(np.pi / 2.0) @ rot_z(np.pi), [0.0, 0.0, 0.0])

#: The placement as measured.
T_WORLD_FROM_CBCT_MEASURED = compose(T_ROBOT_FROM_PHANTOM, LIE_DOWN)

#: CBCT (DICOM-LPS, metres) -> robot base. The placement every reslice uses.
T_WORLD_FROM_CBCT = compose(translation(PHANTOM_MIDDLE_M), _pose(PHANTOM),
                            translation(-np.asarray(PHANTOM_MIDDLE_M)), T_WORLD_FROM_CBCT_MEASURED)


def probe_pose_world(T_world_from_ee: np.ndarray) -> np.ndarray:
    """Probe pose in the robot base frame (m) from a recorded pose (m)."""
    return compose(T_world_from_ee, T_EE_FROM_PROBE)


def probe_pose_cbct(T_world_from_ee: np.ndarray, T_world_from_cbct: np.ndarray = T_WORLD_FROM_CBCT,
                    T_ee_from_probe: np.ndarray = T_EE_FROM_PROBE) -> np.ndarray:
    """``T_cbct_from_probe`` in **mm** from a recorded pose (m) -- the reslice input."""
    return meters_to_mm(invert(T_world_from_cbct) @ np.asarray(T_world_from_ee, float) @ T_ee_from_probe)


@dataclass(frozen=True)
class Rig:
    """The three calibrated links of one session. The default is the calibration above.

    ``corrections`` may hold one more rigid transform per sweep (CBCT frame, mm); the default rig needs none.
    """

    T_ee_from_probe: np.ndarray = field(default_factory=T_EE_FROM_PROBE.copy)
    T_world_from_cbct: np.ndarray = field(default_factory=T_WORLD_FROM_CBCT.copy)
    image_delay_s: float = IMAGE_DELAY_S
    corrections: dict[str, np.ndarray] = field(default_factory=dict)

    @classmethod
    def load(cls, path=None) -> Rig:
        """A rig written by ``scripts/calibrate_rig.py``; without a path, the default."""
        if path is None:
            return cls()
        d = json.loads(Path(path).read_text())
        return cls(np.array(d["T_ee_from_probe"], float), np.array(d["T_world_from_cbct"], float),
                   float(d["image_delay_s"]), {k: np.array(v, float) for k, v in d.get("corrections", {}).items()})

    def poses_cbct(self, ee_poses: np.ndarray, sweep: str = "") -> np.ndarray:
        """``T_cbct_from_probe`` (mm) for an ``(N, 4, 4)`` stack of recorded poses."""
        C = self.corrections.get(sweep, np.eye(4))
        return np.stack([C @ probe_pose_cbct(T, self.T_world_from_cbct, self.T_ee_from_probe) for T in np.asarray(ee_poses)])


def sequence_probe_poses_cbct(ee_poses: np.ndarray) -> np.ndarray:
    """:func:`probe_pose_cbct` over an ``(N, 4, 4)`` stack of recorded poses."""
    return Rig().poses_cbct(ee_poses)
