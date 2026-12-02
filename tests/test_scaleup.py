import numpy as np

from deepussim.data import load_sample
from deepussim.geometry import make_transform, meters_to_mm, mm_to_meters, rot_x
from deepussim.scaleup import generate_dataset, pose_convergence


def _poses():
    return [make_transform(rot_x(np.pi / 2), [x, -40.0, 0.0]) for x in (-5.0, 0.0, 5.0)]


def test_no_sim_dataset(tmp_path, phantom, small_fan):
    volume, labels = phantom
    counts = generate_dataset(tmp_path, volume, _poses(), small_fan, renderer=lambda s: s, labels=labels)
    assert counts["written"] == 3
    s = load_sample(tmp_path / "sample_000000.npz")
    assert s.image.shape == small_fan.shape and s.mask.shape == small_fan.shape and s.force is None


class FakeScene:
    """Reaches every target except the last one (IK stall far away, but grazing contact)."""

    def __init__(self):
        self.calls, self.T = 0, None

    def servo_to_force(self, T, target_n):
        self.calls += 1
        self.T = np.array(T)
        if self.calls == 3:
            self.T[:3, 3] += [0.05, 0.0, 0.0]          # 50 mm lateral miss

    def in_contact(self):
        return True

    def probe_pose(self):
        return self.T

    def contact_force(self):
        return np.array([0.0, 0.0, 5.0])


def test_sim_gate_drops_unreached_poses(tmp_path, phantom, small_fan):
    volume, labels = phantom
    counts = generate_dataset(tmp_path, volume, _poses(), small_fan, renderer=lambda s: s,
                              labels=labels, scene=FakeScene(), T_world_from_cbct=np.eye(4))
    assert counts == {"written": 2, "no_contact": 0, "not_reached": 1, "empty": 0}
    assert np.allclose(load_sample(tmp_path / "sample_000000.npz").force, [0, 0, 5])


def test_pose_convergence_splits_axial_and_lateral():
    T = mm_to_meters(_poses()[0])
    A = T.copy()
    A[:3, 3] += 0.004 * T[:3, 2] + 0.002 * T[:3, 0]
    lat, ax, rot = pose_convergence(T, A)
    assert np.isclose(lat, 2.0) and np.isclose(ax, 4.0) and rot < 1e-6
    assert np.allclose(meters_to_mm(mm_to_meters(T)), T)
