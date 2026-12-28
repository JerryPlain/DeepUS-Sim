import numpy as np

from deepussim.viz.display import crop_box, log_view, overlay, smooth_mask, stretch


def test_display_helpers(small_fan):
    support = small_fan.support_mask()
    box = crop_box(support)
    assert support[box].sum() == support.sum()
    img = np.random.default_rng(0).random(small_fan.shape) * 0.3 * support
    shown = stretch(img, support)
    assert np.isclose(np.percentile(shown[support], 99.5), 1.0, atol=0.01) and np.all(shown[~support] == 0)
    seen = log_view(img, support)
    assert seen.min() >= 0 and seen.max() <= 1 and np.all(seen[~support] == 0)
    mask = np.zeros(small_fan.shape, bool)
    mask[50:80, 60:100] = True
    assert abs(int(smooth_mask(mask).sum()) - int(mask.sum())) < 0.05 * mask.sum()
    tinted = overlay(np.zeros(small_fan.shape), mask, "#ff0000", alpha=0.5)
    assert np.allclose(tinted[60, 70], [0.5, 0, 0]) and np.all(tinted[~mask] == 0)
