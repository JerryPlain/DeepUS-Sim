"""The joint calibration on a made-up session: a volume with vessels, an arm that moves, pictures that come late."""
import numpy as np
import pytest

pytest.importorskip("torch")

from deepussim.calib.joint import NAMES, JointCalibration, ee_from_probe, world_from_cbct
from deepussim.data import Volume
from deepussim.data.sequence import Sequence, at_capture_time
from deepussim.geometry import invert, make_transform, meters_to_mm, rot_x, rot_y
from deepussim.reslice import render_on_us_grid

TRUE = dict(tilt_x=2.0, tilt_y=-1.0, turn=130.0, x=-3.0, y=5.0, z=80.0, phantom_x=4.0, phantom_y=-2.0, delay=0.4)
MEASURED = make_transform(np.eye(3), [0.5, 0.1, 0.05])


@pytest.fixture(scope="module")
def problem(request):
    from deepussim.calib.fan import UsFan

    fan = UsFan(apex_x_px=80.0, apex_y_px=-60.0, r0_px=70.0, r1_px=170.0, fov_deg=57.0, spacing_mm=1.0, rows=120, cols=160)
    rng, n = np.random.default_rng(0), 90
    grid = np.stack(np.mgrid[0:n, 0:n, 0:n], -1) * 2.0                                       # 2 mm voxels
    data = np.full((n, n, n), 1000.0, np.float32)
    for k in range(24):                                                                      # vessels, some denser, some less
        a, d = rng.uniform(20, 160, 3), rng.normal(size=3)
        d /= np.linalg.norm(d)
        off = grid - a
        data[np.linalg.norm(off - (off @ d)[..., None] * d, axis=-1) < rng.uniform(4, 8)] = 1130.0 if k % 2 else 880.0
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    affine[:3, 3] = [-90.0, -90.0, 0.0]
    volume = Volume(data, affine)

    p = np.array([TRUE.get(k, 0.0) for k in NAMES])
    probe = JointCalibration(volume, [_still(fan)], fan, MEASURED, device="cpu")             # only for the middle
    E, W = ee_from_probe(p), world_from_cbct(p, MEASURED, probe.middle_m)
    sweeps = []
    for k in range(3):
        t = np.arange(0.0, 12.0, 0.2)
        poses = []                                                                           # the hand, over the body
        for u in t:
            face = make_transform(rot_x(np.pi + 0.35 * np.sin(0.9 * u + k)) @ rot_y(0.3 * np.cos(0.7 * u + 2 * k)),
                                  [0.5 + 0.03 * np.sin(1.3 * u + k), 0.1 + 0.03 * np.cos(u + 2 * k), 0.05 + 0.176])
            poses.append(face @ invert(ee_from_probe(p)))
        arm = Sequence(f"scan{k}", np.zeros((len(t), *fan.shape), np.uint8), np.stack(poses), np.ones(len(t), bool), {"stamps": t})
        taken = at_capture_time(arm, TRUE["delay"])                                          # where the arm was at each picture
        images = []
        for T in taken.poses:
            cut, _ = render_on_us_grid(volume, meters_to_mm(invert(W) @ T @ E), fan)
            dark = np.abs(cut - 1000.0) > 60
            images.append(np.where(cut > 0, np.where(dark, 40, 120), 0) * rng.uniform(0.8, 1.2, cut.shape) * fan.support_mask())
        first = len(t) - len(images)
        arm.images[first:] = np.clip(images, 0, 255).astype(np.uint8)
        arm.contact[:first] = False
        sweeps.append(arm)
    return JointCalibration(volume, sweeps, fan, MEASURED, frames_per_sweep=24, device="cpu"), p


def _still(fan) -> Sequence:
    return Sequence("scan0", np.full((3, *fan.shape), 100, np.uint8), np.tile(np.eye(4), (3, 1, 1)), np.ones(3, bool),
                    {"stamps": np.arange(3.0)})


def test_the_truth_scores_best(problem):
    calibration, p = problem
    wrong = np.tile(p, (4, 1))
    for row, (name, by) in enumerate((("turn", 180.0), ("delay", -0.4), ("z", 12.0), ("phantom_x", 12.0))):
        wrong[row, NAMES.index(name)] += by
    truth, others = float(calibration.score(p)[0]), calibration.score(wrong).numpy()
    assert truth > 0.4
    assert truth > others.max() + 0.1


def test_the_search_finds_its_way_back(problem):
    calibration, p = problem
    start = p.copy()
    start[[NAMES.index(k) for k in ("turn", "x", "z", "phantom_y", "delay")]] += [6.0, 5.0, -5.0, 6.0, 0.15]
    before = float(calibration.score(start)[0])
    after, found = calibration.search(start, rounds=14, population=64, share=0.5)
    assert after > before + 0.1
    assert abs(found[NAMES.index("turn")] - p[2]) < 3.0
    assert abs(found[NAMES.index("delay")] - TRUE["delay"]) < 0.1
