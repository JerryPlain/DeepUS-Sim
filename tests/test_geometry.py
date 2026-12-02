import numpy as np

from deepussim import geometry as g


def test_invert_compose_roundtrip():
    T = g.make_transform(g.rot_z(0.3) @ g.rot_x(-1.1), [1.0, -2.0, 3.0])
    assert np.allclose(g.compose(T, g.invert(T)), np.eye(4))
    assert g.is_rigid(T)


def test_apply_matches_matrix_product():
    T = g.make_transform(g.rot_y(0.7), [0.5, 0.0, -1.0])
    p = np.array([[1.0, 2.0, 3.0], [-1.0, 0.0, 4.0]])
    expected = (T @ np.c_[p, np.ones(2)].T).T[:, :3]
    assert np.allclose(g.apply(T, p), expected)
    assert np.allclose(g.apply(T, p[0]), expected[0])


def test_quaternion_roundtrip_all_branches():
    for R in (np.eye(3), g.rot_x(np.pi), g.rot_y(np.pi), g.rot_z(np.pi), g.rot_x(2.0) @ g.rot_z(-1.0)):
        assert np.allclose(g.quat_to_mat(g.mat_to_quat(R)), R, atol=1e-9)


def test_units_and_angles():
    T = g.translation([0.1, 0.2, 0.3])
    assert np.allclose(g.mm_to_meters(g.meters_to_mm(T)), T)
    assert np.isclose(g.rotation_angle_deg(np.eye(4), g.make_transform(g.rot_z(np.pi / 6), [0, 0, 0])), 30.0)
