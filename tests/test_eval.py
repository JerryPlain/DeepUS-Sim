import numpy as np

from deepussim.eval.confidence import confidence_map, separation_auc
from deepussim.eval.realism import frechet, nakagami_m, realism_vs_real
from deepussim.eval.segmentation import dice_iou, surface_dice
from deepussim.labels import MaskRule, clean_organ_mask


def test_dice_and_surface_dice():
    a = np.zeros((50, 50), bool)
    a[10:30, 10:30] = True
    b = np.roll(a, 2, axis=1)
    d, iou = dice_iou(a, b)
    assert 0.85 < d < 1 and iou < d
    assert surface_dice(a, b, tau_px=2.0) == 1.0
    assert surface_dice(a, b, tau_px=0.5) < 1.0


def test_separation_auc():
    assert separation_auc(np.arange(10.0), np.arange(10.0)) == 0.5
    assert separation_auc(np.arange(10.0), np.arange(10.0) + 100) == 1.0


def test_confidence_decreases_with_depth():
    rng = np.random.default_rng(0)
    img = np.clip(rng.normal(0.5, 0.05, (120, 80)), 0, 1)
    conf = confidence_map(img, max_rows=60)
    assert conf[10:20].mean() > conf[100:110].mean()


def test_realism_floor_and_frechet():
    rng = np.random.default_rng(0)
    real = rng.random((12, 40, 40)).astype(np.float32)
    masks = np.ones_like(real, bool)
    r = realism_vs_real(real, masks, real, masks)
    assert r["hist_w1"] < 1e-6 and r["texture_frechet"] < 1e-3
    assert np.isfinite(nakagami_m(real[0], masks[0]))
    assert frechet(rng.random((30, 3)), rng.random((30, 3)) + 5) > 50


def test_mask_rule_negative_and_positive():
    us = np.full((80, 60), 120, np.uint8)
    organ = np.zeros((80, 60), bool)
    assert clean_organ_mask(us, organ).decision == "negative"
    organ[5:30, 10:50] = True
    d = clean_organ_mask(us, organ, MaskRule(crop_floor=0.0))
    assert d.decision == "positive" and d.mask.sum() == organ.sum()


def test_frame_diversity_flags_collapse():
    from deepussim.eval.realism import frame_diversity

    rng = np.random.default_rng(0)
    varied = rng.random((20, 30, 30)).astype(np.float32)
    collapsed = np.repeat(varied[:1], 20, axis=0) + 0.001 * rng.random((20, 30, 30))
    assert frame_diversity(varied) > 10 * frame_diversity(collapsed)


def _sweep(n=24):
    """Pictures of one sweep: the same bright-to-dark look in all, and a dark spot that moves."""
    rows, cols = np.mgrid[0:160, 0:200]
    look = np.linspace(1.0, 0.1, 160)[:, None] * np.ones(200)
    return np.stack([look - 0.35 * (np.hypot(rows - 80, cols - 20 - 160 * k / n) < 25) for k in range(n)]).astype(np.float32)


def test_anatomy_correlation_sees_what_similarity_does_not():
    from deepussim.eval.anatomy import anatomy_by_sweep, anatomy_correlation, intervals

    real, support = _sweep(), np.ones((160, 200), bool)
    noise = np.random.default_rng(0).normal(0, 0.05, real.shape)
    own, other = anatomy_correlation(real + noise, real, support)
    assert own.mean() > 0.9 and other.mean() < 0.2
    blind = np.repeat(real.mean(0, keepdims=True), len(real), 0) + noise            # always draws the common look
    assert abs(anatomy_correlation(blind, real, support)[0].mean()) < 0.2
    assert anatomy_correlation(blind, real, support, common=True)[0].mean() > 0.8   # the ordinary similarity is taken in
    wrong_way = 2 * real.mean(0) - real
    assert anatomy_correlation(wrong_way, real, support)[0].mean() < -0.9
    low, high = intervals({"a": other, "b": own})["a"]
    assert low < other.mean() < high
    both = anatomy_by_sweep(np.concatenate([real, blind]), np.concatenate([real, real]), np.repeat(["a", "b"], len(real)), support)
    assert both["a"][0] > 0.9 > both["b"][0]


def test_nearest_view(small_fan):
    from deepussim.eval.anatomy import nearest_views
    from deepussim.geometry import rot_x

    recorded = np.tile(np.eye(4), (4, 1, 1))
    recorded[1:3, 0, 3] = 10.0, 20.0                                         # two shifts, and one tilt on the spot
    recorded[3, :3, :3] = rot_x(np.deg2rad(20.0))
    asked = np.tile(np.eye(4), (3, 1, 1))
    asked[0, :3, 3] = 12.0, 0.0, 0.0
    asked[1, :3, :3] = rot_x(np.deg2rad(19.0))
    asked[2, :3, 3] = 0.0, 0.0, 4.0
    index, mm = nearest_views(asked, recorded, small_fan)
    assert index.tolist() == [1, 3, 0] and np.allclose(mm[[0, 2]], (2.0, 4.0))
    assert 0.2 < mm[1] < 2.0                                                 # one degree moves the depth by a millimetre


def test_echo_is_measured_back(small_fan):
    """Pictures that follow a known law; the fit has to find that law."""
    import pytest

    pytest.importorskip("torch")
    from deepussim.calib.echo import GREY, fit_echoes

    rng, support = np.random.default_rng(0), small_fan.support_mask()
    r, _ = small_fan.polar_of_pixels()
    depth_cm = (r - small_fan.r0_px) * small_fan.spacing_mm / 10
    law = np.interp(GREY, (0.15, 0.45, 0.90), (-9.0, 0.0, -9.0))
    cuts = np.stack([np.kron(rng.uniform(0.16, 0.88, (6, 8)), np.ones((20, 20))) for _ in range(12)]) * support
    real = np.clip(1 + (-25 - 2.0 * depth_cm + np.interp(cuts, GREY, law)) / 50, 0, 1) * support
    fit = fit_echoes(cuts.astype(np.float32), real.astype(np.float32), small_fan, points=200_000, steps=400)
    assert np.abs(np.array(fit.echo_db) - (law - law.max()))[1:-1].max() < 1.5
    assert abs(fit.fall_db_cm - 2.0) < 0.3
