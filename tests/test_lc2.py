import numpy as np
import pytest

from deepussim.lc2 import lc2_map, lc2_similarity


def test_lc2_high_for_linear_combination_low_for_noise():
    rng = np.random.default_rng(0)
    ct = np.cumsum(rng.normal(size=(64, 64)), axis=0)
    g = np.hypot(*np.gradient(ct))
    assert lc2_similarity(2.0 * ct + 0.5 * g + 1.0, ct) > 0.95
    assert lc2_similarity(rng.normal(size=(64, 64)), ct) < 0.2


def test_lc2_weighs_by_texture_and_mask():
    rng = np.random.default_rng(1)
    ct = np.cumsum(rng.normal(size=(64, 64)), axis=1)
    us = ct.copy()
    us[:, 32:] = rng.normal(size=(64, 32)) * ct.std()
    left = np.zeros((64, 64))
    left[:, :24] = 1
    assert lc2_similarity(us, ct, mask=left) > 0.95 > lc2_similarity(us, ct)
    assert np.all(lc2_map(np.zeros((64, 64)), ct)[1] == 0)                 # a black picture has no weight
    with pytest.raises(ValueError):
        lc2_similarity(us, ct[:32])
