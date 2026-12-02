import numpy as np

from deepussim.geometry import make_transform, rot_x, rotation_angle_deg
from deepussim.trajectory import (
    BeamNovelty,
    TiltConfig,
    generate_tilt_trajectories,
    greedy_keyframes,
    resample_poses,
    tilt_pose,
)


def _line(n=10, y=0.0):
    return np.stack([make_transform(rot_x(np.pi), [x, y, 0.0]) for x in np.linspace(0, 45, n)])


def test_tilt_keeps_position_and_bounds_angle():
    p = _line()[3]
    t = tilt_pose(p, 16.0, 12.0)
    assert np.allclose(t[:3, 3], p[:3, 3])
    assert 16.0 <= rotation_angle_deg(p, t) <= 16.0 + 12.0


def test_resample_endpoints():
    line = _line()
    out = resample_poses(line, 4)
    assert np.allclose(out[0], line[0]) and np.allclose(out[-1], line[-1])


def test_beam_novelty_of_real_pose_is_zero():
    line = _line()
    nov, near, _ = BeamNovelty(line)(line[2])
    assert nov < 1e-3 and near < 1e-9


def test_generate_keeps_the_most_novel_valid_sweeps():
    lines = {"a.npz": _line(), "b.npz": _line(y=20.0)}
    cfg = TiltConfig(lat_tilts_deg=(-10, 10, 20), elev_tilts_deg=(0,), per_line=5, n_trajectories=2)
    res = generate_tilt_trajectories(lines, coverage_fn=lambda p: 1.0, cfg=cfg, log=lambda *_: None)
    assert len(res["selected_candidate_ids"]) == 2
    assert res["beam_novelty_deg"].min() > 19.0          # the 20-degree sweeps win
    assert len(res["poses_cbct_mm"]) == 10


def test_greedy_keyframes():
    assert greedy_keyframes(_line(n=10), dt_mm=10.0, dr_deg=90) == [0, 2, 4, 6, 8]   # 5 mm spacing
