import numpy as np

from deepussim.geometry import make_transform, rot_x
from deepussim.lc2 import (
    FrameTarget,
    LC2Problem,
    correction_matrix,
    lc2_similarity,
    register_global,
)
from deepussim.reslice import ProbeGeometry


def test_lc2_high_for_linear_combination_low_for_noise():
    rng = np.random.default_rng(0)
    ct = np.cumsum(rng.normal(size=(64, 64)), axis=0)
    g = np.hypot(*np.gradient(ct))
    assert lc2_similarity(2.0 * ct + 0.5 * g + 1.0, ct) > 0.95
    assert lc2_similarity(rng.normal(size=(64, 64)), ct) < 0.2


def test_correction_rotates_about_center():
    c = np.array([10.0, -5.0, 3.0])
    C = correction_matrix([0, 0, 90, 0, 0, 0], c)
    assert np.allclose(C[:3, :3] @ c + C[:3, 3], c)


def test_global_registration_recovers_a_shift(phantom):
    volume, _ = phantom
    geom = ProbeGeometry(radius_mm=30, fov_deg=50, depth_mm=50, n_ax=64, n_lat=48)
    base = make_transform(rot_x(np.pi / 2), [0.0, 0.0, 0.0])
    true = [base @ make_transform(np.eye(3), [x, 0, 0]) for x in (-8.0, 0.0, 8.0)]
    prob = LC2Problem(volume, geom)
    shift = make_transform(np.eye(3), [3.0, 0.0, 0.0])
    prob.frames = [FrameTarget(i, prob.cbct_polar(T), shift @ T) for i, T in enumerate(true)]
    res = register_global(prob, max_trans_mm=6, max_rot_deg=3, maxiter=40)
    assert res["lc2_after"].mean() > res["lc2_before"].mean()
    err = np.linalg.norm(res["refined_poses"][1][:3, 3] - true[1][:3, 3])
    assert err < 0.7 * 3.0                                # better than the 3 mm init
