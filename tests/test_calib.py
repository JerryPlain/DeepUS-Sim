import numpy as np

from deepussim.calib import (
    T_EE_FROM_PROBE,
    T_WORLD_FROM_CBCT,
    UsFan,
    fit_fan_pixels,
    probe_pose_cbct,
)
from deepussim.calib.fan import unwrap_fan
from deepussim.geometry import invert, is_rigid, make_transform, rot_x


def test_hand_eye_is_45_deg_and_183_mm():
    assert is_rigid(T_EE_FROM_PROBE)
    assert np.allclose(T_EE_FROM_PROBE[:3, 3], [0, 0, 0.183])
    assert np.isclose(np.degrees(np.arctan2(T_EE_FROM_PROBE[1, 0], T_EE_FROM_PROBE[0, 0])), -45.0)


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


def test_skin_seat_moves_faces_onto_the_skin(phantom):
    from deepussim.calib.seat import seat_offset_mm, skin_depths
    from deepussim.geometry import translation

    volume, _ = phantom                         # body: the volume interior; air outside
    volume.data[:, :, 80:] = 0.0                # "skin" at voxel k = 80 -> z = 32 mm
    # probes looking down (-z) with their faces at z = 12 mm, i.e. 20 mm inside the body
    poses = [make_transform(rot_x(np.pi), [x, 0.0, 12.0]) for x in (-5.0, 0.0, 5.0)]
    assert np.allclose(skin_depths(volume, poses), 20.0, atol=1.0)
    off = seat_offset_mm(volume, poses)
    seated = [translation(-off) @ T for T in poses]
    assert np.allclose(skin_depths(volume, seated), 0.0, atol=1.0)
