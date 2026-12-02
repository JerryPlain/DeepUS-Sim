"""Shared synthetic fixtures (no data, no GPU)."""
import numpy as np
import pytest

from deepussim.calib.fan import UsFan
from deepussim.data import Volume


@pytest.fixture
def small_fan() -> UsFan:
    """A 120 x 160 display fan with the real probe's proportions (1 mm / px)."""
    return UsFan(apex_x_px=80.0, apex_y_px=-60.0, r0_px=70.0, r1_px=170.0, fov_deg=57.0,
                 spacing_mm=1.0, rows=120, cols=160)


@pytest.fixture
def ramp_volume() -> Volume:
    """Volume whose value is the world z coordinate (mm): easy to check sampling analytically."""
    n = 200
    k = np.arange(n, dtype=np.float32)
    data = np.broadcast_to(k[None, None, :], (n, n, n)).copy()
    affine = np.eye(4)
    affine[:3, 3] = -100.0                     # voxel (100,100,100) at the origin
    return Volume(data, affine)


@pytest.fixture
def phantom() -> tuple[Volume, Volume]:
    """Box phantom with two 'organs' (labels 1, 2) and a bright wall, 1 mm voxels."""
    n = 96
    rng = np.random.default_rng(0)
    ii, jj, kk = np.mgrid[0:n, 0:n, 0:n].astype(float)
    inten = np.full((n, n, n), 0.2, np.float32)
    lab = np.zeros((n, n, n), np.int16)
    s1 = (ii - 48) ** 2 + (jj - 40) ** 2 + (kk - 60) ** 2 < 18 ** 2
    s2 = ((ii - 62) / 12) ** 2 + ((jj - 58) / 9) ** 2 + ((kk - 40) / 12) ** 2 < 1
    inten[s1], lab[s1] = 0.5, 1
    inten[s2], lab[s2] = 0.8, 2
    inten += rng.normal(0, 0.02, inten.shape).astype(np.float32)
    affine = np.eye(4)
    affine[:3, 3] = -48.0
    return Volume(inten, affine), Volume(lab, affine)
