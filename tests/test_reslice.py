import numpy as np

from deepussim.reslice import (
    ProbeGeometry,
    fraction_inside,
    labels_on_us_grid,
    render_on_us_grid,
    reslice_polar,
)


def test_display_grid_samples_the_right_depth(ramp_volume, small_fan):
    img, valid = render_on_us_grid(ramp_volume, np.eye(4), small_fan)
    rows = np.arange(small_fan.rows)[:, None] * np.ones((1, small_fan.cols))
    expected = (rows - small_fan.apex_y_px) * small_fan.spacing_mm - small_fan.radius_mm + 100.0
    assert valid.sum() > 0.5 * small_fan.support_mask().sum()
    assert np.allclose(img[valid], expected[valid], atol=1e-3)
    assert np.all(img[~valid] == 0.0)


def test_polar_grid_depth_and_coverage(ramp_volume):
    geom = ProbeGeometry(radius_mm=40, fov_deg=40, depth_mm=60, n_ax=30, n_lat=20)
    polar = reslice_polar(ramp_volume, np.eye(4), geom)
    assert np.allclose(polar[:, geom.n_lat // 2], np.linspace(0, 60, 30) + 100, atol=0.3)
    assert fraction_inside(polar) > 0.95


def test_labels_are_never_blended(phantom, small_fan):
    _, labels = phantom
    pose = np.eye(4)
    pose[:3, 3] = [0.0, 0.0, -40.0]
    lab = labels_on_us_grid(labels, pose, small_fan)
    assert set(np.unique(lab)) <= {0, 1, 2}
    assert (lab > 0).any()
