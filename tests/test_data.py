import numpy as np

from deepussim.data import (
    DatasetWriter,
    Sample,
    Volume,
    load_sample,
    load_sequence,
    load_volume,
    save_volume,
)
from deepussim.data.rosbag import nearest_indices, pose_matrix_from_ros, to_grayscale
from deepussim.data.sequence import Sequence, at_capture_time, natural_key


def test_volume_io_roundtrip(tmp_path):
    affine = np.diag([0.5, 0.5, 0.5, 1.0])
    affine[:3, 3] = [1.0, 2.0, 3.0]
    v = Volume(np.random.default_rng(0).random((5, 6, 7)).astype(np.float32), affine)
    save_volume(tmp_path / "v.nrrd", v)
    w = load_volume(tmp_path / "v.nrrd")
    assert np.allclose(w.data, v.data) and np.allclose(w.affine, v.affine)
    assert np.allclose(w.voxel_to_mm(w.mm_to_voxel([[1.0, 2.0, 3.0]])), [[1.0, 2.0, 3.0]])


def test_sequence_roundtrip_and_sorting(tmp_path):
    s = Sequence("scan3", np.zeros((4, 8, 8), np.uint8), np.tile(np.eye(4), (4, 1, 1)),
                 np.array([1, 0, 1, 1], bool), {"stamps": np.arange(4.0)})
    t = load_sequence(s.save(tmp_path / "scan3.npz"), delay_s=0)
    assert list(t.contact_indices) == [0, 2, 3] and "stamps" in t.extra
    assert list(t.recorded_index) == [0, 1, 2, 3]
    assert sorted(["scan10.npz", "scan2.npz"], key=natural_key) == ["scan2.npz", "scan10.npz"]


def test_dataset_writer(tmp_path):
    with DatasetWriter(tmp_path, meta={"x": 1}) as w:
        w.add(Sample(np.zeros((4, 4)), np.eye(4), mask=np.ones((4, 4)), meta={"index": 0}))
    s = load_sample(tmp_path / "sample_000000.npz")
    assert s.mask.dtype == np.int16 and s.meta == {"index": 0}


def test_rosbag_helpers():
    assert list(nearest_indices([0.9, 2.2, 5.0], [0.0, 1.0, 2.0, 3.0])) == [1, 2, 3]
    T = pose_matrix_from_ros([1, 2, 3], [0, 0, 0, 1])
    assert np.allclose(T, np.r_[np.c_[np.eye(3), [1, 2, 3]], [[0, 0, 0, 1]]])
    assert to_grayscale(np.full((2, 2, 3), 100, np.uint8)).dtype == np.uint8


def test_every_picture_gets_the_pose_at_which_it_was_taken():
    """The arm moves 10 mm a second along x and turns 9 degrees a second about z; the pictures come 0.5 s late."""
    from deepussim.geometry import make_transform, rot_z

    t = np.arange(0.0, 4.0, 0.2)
    poses = np.stack([make_transform(rot_z(np.deg2rad(9.0 * u)), [0.01 * u, 0.0, 0.3]) for u in t])
    s = Sequence("scan1", np.arange(len(t), dtype=np.uint8)[:, None, None] * np.ones((1, 4, 4), np.uint8), poses,
                 np.ones(len(t), bool), {"stamps": 100.0 + t, "note": np.array("x")})
    got = at_capture_time(s, 0.5)
    assert list(got.recorded_index) == list(range(3, len(t)))              # nobody recorded the pose of the first three
    assert got.images[0, 0, 0] == 3 and len(got.extra["stamps"]) == len(got)
    assert np.allclose(got.poses[:, 0, 3], 0.01 * (t[3:] - 0.5))
    assert np.allclose(np.degrees(np.arctan2(got.poses[:, 1, 0], got.poses[:, 0, 0])), 9.0 * (t[3:] - 0.5))


def test_one_grey_window_for_every_cut():
    """An organ keeps its brightness, whatever else is in the picture."""
    from deepussim.reslice import grey

    data = np.zeros((40, 40, 40), np.float32)
    data[5:35, 5:35, 5:35] = 1000.0
    v = Volume(data, np.eye(4))
    assert v.typical_tissue == 1000.0 and 0 < v.skin_level < 1000.0
    lo, hi = v.window
    assert np.allclose(grey(np.array([0.0, lo, 1000.0, hi, 9999.0]), v.window), [0.0, 0.0, (1000.0 - lo) / (hi - lo), 1.0, 1.0])
