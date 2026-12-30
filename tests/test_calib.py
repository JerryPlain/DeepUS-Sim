import numpy as np

from deepussim.calib import (
    T_EE_FROM_PROBE,
    T_FLANGE_FROM_EE,
    T_WORLD_FROM_CBCT,
    T_WORLD_FROM_CBCT_MEASURED,
    Rig,
    UsFan,
    fit_fan_pixels,
    probe_pose_cbct,
)
from deepussim.calib.fan import unwrap_fan, wrap_fan
from deepussim.geometry import (
    invert,
    is_rigid,
    make_transform,
    rot_x,
    rotation_angle_deg,
    translation,
)


def test_the_length_of_the_hand_is_counted_once():
    """The recorded frame already lies 103.4 mm in front of the flange; the probe face is 185 mm from the flange."""
    assert is_rigid(T_EE_FROM_PROBE) and is_rigid(T_FLANGE_FROM_EE)
    assert 0.075 < T_EE_FROM_PROBE[2, 3] < 0.090
    assert np.isclose((T_FLANGE_FROM_EE @ T_EE_FROM_PROBE)[2, 3], 0.1846, atol=1e-3)


def test_the_correction_of_the_measured_phantom_pose_is_small():
    middle = np.array([0.0, 0.0, 0.0, 1.0])
    assert np.linalg.norm((T_WORLD_FROM_CBCT @ middle - T_WORLD_FROM_CBCT_MEASURED @ middle)[:3]) < 0.015
    assert rotation_angle_deg(T_WORLD_FROM_CBCT, T_WORLD_FROM_CBCT_MEASURED) < 3.0


def test_rig_files(tmp_path):
    import json
    from pathlib import Path

    old = Rig.load(Path(__file__).resolve().parents[1] / "configs" / "rig_superseded.json")
    assert old.image_delay_s == 0.0 and len(old.corrections) == 15
    pose = make_transform(rot_x(np.pi), [0.5, 0.3, 0.4])[None]
    assert np.allclose(old.poses_cbct(pose, "scan2"), old.corrections["scan2"] @ old.poses_cbct(pose))
    rig = Rig()
    (tmp_path / "rig.json").write_text(json.dumps({"T_ee_from_probe": rig.T_ee_from_probe.tolist(), "image_delay_s": 0.5,
                                                   "T_world_from_cbct": rig.T_world_from_cbct.tolist()}))
    assert np.allclose(Rig.load(tmp_path / "rig.json").poses_cbct(pose), [probe_pose_cbct(pose[0])])


def test_placement_is_rigid_and_chain_is_mm():
    assert is_rigid(T_WORLD_FROM_CBCT)
    ee = T_WORLD_FROM_CBCT @ make_transform(np.eye(3), [0.01, 0.02, 0.03]) @ invert(T_EE_FROM_PROBE)
    assert np.allclose(probe_pose_cbct(ee)[:3, 3], [10.0, 20.0, 30.0])


def test_downward_press_images_into_the_body():
    """Belly-up lie-down: a probe pressing straight down (world -z) looks along CBCT +y (anterior->posterior)."""
    probe_down = make_transform(rot_x(np.pi), [0.5, 0.3, 0.4])          # probe +z -> world -z
    axial_cbct = probe_pose_cbct(probe_down @ invert(T_EE_FROM_PROBE))[:3, 2]
    assert axial_cbct[1] > 0.95


def _synthetic_bmode(fan: UsFan) -> np.ndarray:
    img = np.zeros(fan.shape, np.uint8)
    img[fan.support_mask()] = 120
    return img


def test_fan_fit_recovers_geometry(small_fan):
    fit = fit_fan_pixels(_synthetic_bmode(small_fan))
    assert abs(fit.apex_px[0] - small_fan.apex_x_px) < 2.0
    assert abs(fit.apex_px[1] - small_fan.apex_y_px) < 4.0
    assert abs(fit.fov_deg - small_fan.fov_deg) < 2.0
    assert abs(fit.r1_px - small_fan.r1_px) < 4.0


def test_a_dark_side_or_steered_beams_do_not_move_the_fan():
    """Our scanner's own sector: the sides cross 73 px below the centre of the arcs, and one of them had no contact."""
    yy, xx = np.mgrid[0:660, 0:880].astype(float)
    r, side = np.hypot(xx - 439.5, yy + 335.0), np.degrees(np.arctan2(np.abs(xx - 439.5), yy + 262.1))
    image = np.where((r >= 380.9) & (r <= 991.9) & (side <= 34.6), 60, 0).astype(np.uint8)
    dark = image.copy()
    dark[(xx < 330 - 0.35 * yy) & (yy > 25)] = 0
    for picture in (image, dark):
        fit = fit_fan_pixels(picture)
        assert np.allclose(fit.apex_px, (439.5, -335.0), atol=2.0)
        assert abs(fit.r0_px - 380.9) < 2.0 and abs(fit.r1_px - 991.9) < 2.0
        assert abs(fit.fov_deg / 2.0 - 31.8) < 0.5                       # seen from the centre, at the bottom


def test_display_and_polar_grids_agree(small_fan):
    """The display->probe mapping and the polar grid describe the same physical fan."""
    geom = small_fan.to_probe_geometry(n_ax=50, n_lat=40)
    pts = geom.plane_grid()                                   # probe mm
    col = pts[0] / small_fan.spacing_mm + small_fan.apex_x_px
    row = (pts[2] + small_fan.radius_mm) / small_fan.spacing_mm + small_fan.apex_y_px
    r = np.hypot(col - small_fan.apex_x_px, row - small_fan.apex_y_px)
    assert np.all((r >= small_fan.r0_px - 1e-6) & (r <= small_fan.r1_px + 1e-6))
    # unwrap a radial ramp: every polar row should be constant
    rr, _ = small_fan.polar_of_pixels()
    polar = unwrap_fan(rr, small_fan, n_ax=50, n_lat=40)
    assert np.allclose(polar[:, 5:-5].std(axis=1), 0.0, atol=0.6)


def test_fan_json_roundtrip(tmp_path, small_fan):
    assert UsFan.load(small_fan.save(tmp_path / "fan.json")) == small_fan


def test_scan_conversion_is_the_inverse_of_unwrapping(small_fan):
    rows, cols = np.mgrid[0:small_fan.rows, 0:small_fan.cols]
    image = 0.5 + 0.3 * np.sin(rows / 9.0) * np.cos(cols / 11.0)
    back = wrap_fan(unwrap_fan(image, small_fan, 300, 200), small_fan)
    support = small_fan.support_mask()
    inner = support & np.roll(support, 3, 0) & np.roll(support, -3, 0) & np.roll(support, 3, 1) & np.roll(support, -3, 1)
    assert np.abs(back - image)[inner].max() < 0.02
    assert np.all(back[~support] == 0)


def test_skin_depths(phantom):
    from deepussim.calib.skin import skin_depths

    volume, _ = phantom                         # body: the volume interior; air outside
    volume.data[:, :, 80:] = 0.0                # "skin" at voxel k = 80 -> z = 32 mm
    down = [make_transform(rot_x(np.pi), [0.0, 0.0, z]) for z in (12.0, 32.0, 40.0)]
    assert np.allclose(skin_depths(volume, down), [20.0, 0.0, -8.0], atol=1.0)


def test_calibration_numbers_are_the_transforms():
    from deepussim.calib.joint import ee_from_probe, numbers_from, world_from_cbct

    p = np.array([-3.5, 2.0, 133.0, -3.6, 8.0, 81.0, 0.4, -1.5, 1.0, 5.7, 1.0, 3.3, 0.5])
    middle = np.array([0.5, 0.4, 0.3])
    E, W = ee_from_probe(p), world_from_cbct(p, T_WORLD_FROM_CBCT_MEASURED, middle)
    assert np.allclose(numbers_from(E, W, 0.5, T_WORLD_FROM_CBCT_MEASURED, middle), p, atol=1e-6)
    assert np.allclose(world_from_cbct(np.zeros(13), T_WORLD_FROM_CBCT_MEASURED, middle), T_WORLD_FROM_CBCT_MEASURED)
    assert np.allclose(translation(middle)[:3, 3], middle)
