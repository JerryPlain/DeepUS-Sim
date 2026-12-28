"""An organ is outlined from a few seeds, although it differs only little from its surroundings."""
import numpy as np
import pytest

pytest.importorskip("skimage")

from deepussim.data import Volume
from outline_organ import outline


def test_outline_finds_the_organ():
    n = 80
    x, y, z = np.mgrid[0:n, 0:n, 0:n] - (n - 1) / 2.0
    body, organ = (x ** 2 + y ** 2 < 34 ** 2) & (np.abs(z) < 30), (x + 6) ** 2 + (y / 1.2) ** 2 + z ** 2 < 15 ** 2
    data = np.where(body, 1000.0, 0.0) + 90.0 * organ                                      # 9 % denser than the rest
    data[(np.hypot(x + 6, y) < 3) & organ] = 900.0                                         # a vessel inside
    data = (data + np.random.default_rng(0).normal(0, 25, data.shape) * body).astype(np.float32)
    affine = np.eye(4)
    affine[:3, 3] = -(n - 1) / 2.0
    seeds = {"box": [[-30, 30], [-30, 30], [-26, 26]], "wall_mm": 3, "bone": 0.97,
             "inside": [[-6, 9, 0, 7], [-6, -9, 0, 7], [1, 0, 0, 5], [-13, 0, 0, 5], [-6, 0, 9, 4], [-6, 0, -9, 4]],
             "outside": [[18, 0, 0, 4], [-6, 25, 0, 3], [-6, -25, 0, 3], [-6, 0, 22, 4], [-6, 0, -22, 4], [16, 16, 0, 3]]}
    found = outline(Volume(data, affine), seeds)
    assert 2 * (found & organ).sum() / (found.sum() + organ.sum()) > 0.93
    assert found[int(33.5), 39, 39]                                                         # the vessel belongs to it
