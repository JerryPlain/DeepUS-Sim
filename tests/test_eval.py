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
