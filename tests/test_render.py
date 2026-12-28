import numpy as np
import pytest

from deepussim.render.physics import (
    PhysicsParams,
    bmode,
    couple_to_skin,
    display_stages,
    gap_under_probe,
    render_display,
)


def _slab(rows=200, cols=60):
    img = 0.5 + 0.1 * np.random.default_rng(0).random((rows, cols))   # textured tissue
    img[80:85], img[85:88] = 0.05, 1.0                                  # strong interface
    return img


def test_bmode_range_and_determinism():
    a = bmode(_slab(), np.linspace(0, 80, 200))
    b = bmode(_slab(), np.linspace(0, 80, 200))
    assert a.min() >= 0 and a.max() <= 1 and np.array_equal(a, b)


def test_shadowing_darkens_below_reflectors():
    depth = np.linspace(0, 40, 200)
    on, off = (bmode(_slab(), depth, PhysicsParams(shadow_scale=v, speckle_db=0)) for v in (1.0, 0.0))
    assert on[120:180].mean() < off[120:180].mean()


def test_echo_follows_the_measurement_not_the_density():
    """Tissue of the usual grey value is brightest; denser and less dense tissue are both darker."""
    grey = np.repeat([[0.20, 0.45, 0.66]], 200, axis=0)
    depth = np.linspace(0, 40, 200)
    less, usual, denser = bmode(grey, depth, PhysicsParams(speckle_db=0))[100]
    assert usual > less + 0.05 and usual > denser + 0.05
    less, usual, denser = bmode(grey, depth, PhysicsParams(speckle_db=0, echo_db=None))[100]
    assert less < usual < denser


def test_air_gap_darkens_a_line_and_is_filled():
    depth = np.linspace(0, 60, 121)                      # 0.5 mm steps
    lines = np.full((121, 30), 0.5)
    lines[:20, 10:20] = 0.0                              # the face hovers 10 mm above the skin of these lines
    lines[:, 20:] = 0.0                                  # and these meet no tissue at all
    gap = gap_under_probe(lines, depth)
    assert np.allclose(gap[:20], np.repeat([0.0, 10.0], 10)) and np.isinf(gap[20:]).all()
    filled = couple_to_skin(lines, depth)
    assert np.allclose(filled[:, :20], 0.5) and np.all(filled[:, 20:] == 0)
    out = bmode(filled, depth, PhysicsParams(speckle_db=0), gap)
    assert 0.1 < out[60, 5] - out[60, 14] < 0.15         # 6 dB of 50
    assert np.all(out[:, 20:] == 0)


def test_render_display(small_fan):
    cut = np.full(small_fan.shape, 0.5, np.float32) * small_fan.support_mask()
    out = render_display(cut, small_fan)
    assert out.shape == small_fan.shape and np.all(out[~small_fan.support_mask()] == 0)
    stages = display_stages(cut, small_fan)
    assert np.array_equal(stages["bmode"], out)
    assert set(stages) == {"reflection", "backscatter", "attenuation", "shadow", "envelope", "speckled", "bmode"}


torch = pytest.importorskip("torch")


def test_generator_shapes_and_checkpoint_roundtrip(tmp_path):
    from deepussim.render.cut import CUTModel, paired_l1
    from deepussim.render.neural import NeuralRenderer

    model = CUTModel(ngf=8, ndf=8, n_blocks=1, num_patches=16)
    x = torch.rand(2, 1, 32, 48) * 2 - 1
    model.materialize(x)
    loss, fake, parts = model.g_loss(x, x)
    assert fake.shape == x.shape and set(parts) == {"gan", "nce", "nce_idt"}
    assert float(paired_l1(fake, x, blur=3).detach()) >= 0
    torch.save({"G": model.G.state_dict(), "args": {"ngf": 8, "n_blocks": 1}}, tmp_path / "g.pt")
    out = NeuralRenderer(tmp_path / "g.pt", device="cpu").render_batch(np.random.rand(3, 32, 48))
    assert out.shape == (3, 32, 48) and out.min() >= 0 and out.max() <= 1
