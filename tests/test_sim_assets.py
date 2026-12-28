"""The probe in the robot model has to sit where the calibration puts it (no simulator needed)."""
import xml.etree.ElementTree as ET

import numpy as np

from deepussim.geometry import invert, pose_from_pos_quat
from deepussim.sim.scene import FR3_MJCF, SceneConfig


def numbers(text: str) -> np.ndarray:
    return np.array([float(x) for x in text.split()])


def test_probe_mesh_sits_on_the_calibrated_mount():
    geoms = [g for g in ET.parse(FR3_MJCF).iter("geom") if g.get("mesh") == "us_probe"]
    assert {g.get("class") for g in geoms} == {"visual", "collision"}
    mesh = FR3_MJCF.parent / "assets" / "us_probe_hull.obj"
    v = np.array([numbers(line[2:])[:3] for line in mesh.read_text().splitlines() if line.startswith("v ")])
    face = v[v[:, 2] > v[:, 2].max() - 0.004]                             # the last 4 mm: the face of the probe
    for g in geoms:
        T_link_from_mesh = pose_from_pos_quat(numbers(g.get("pos")), numbers(g.get("quat")))
        T = invert(SceneConfig().probe_offset) @ T_link_from_mesh         # mesh -> probe frame (m)
        p = face @ T[:3, :3].T + T[:3, 3]
        assert abs(p[:, 2].max()) < 5e-4                                  # the face touches z = 0 ...
        assert np.abs(p[:, :2].min(0) + p[:, :2].max(0)).max() < 0.012    # ... around the origin ...
        assert np.ptp(p[:, 0]) > 2.5 * np.ptp(p[:, 1])                    # ... and is wide along the image
        assert T[0, 0] > 0.9999
