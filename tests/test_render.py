import numpy as np
import pytest

from deepussim.render.physics import PhysicsParams, bmode, render_display


def _slab(rows=200, cols=60):
    img = 0.5 + 0.1 * np.random.default_rng(0).random((rows, cols))   # textured tissue
    img[80:85], img[85:88] = 0.0, 1.5                                   # strong interface
    return img


def test_bmode_range_and_determinism():
    a = bmode(_slab(), np.linspace(0, 80, 200))
    b = bmode(_slab(), np.linspace(0, 80, 200))
    assert a.min() >= 0 and a.max() <= 1 and np.array_equal(a, b)


def test_shadowing_darkens_below_reflectors():
    depth = np.linspace(0, 40, 200)
    p = dict(speckle_sigma=0.0)
    on = bmode(_slab(), depth, PhysicsParams(shadow_scale=1.0, **p))
    off = bmode(_slab(), depth, PhysicsParams(shadow_scale=0.0, **p))
    assert on[120:180].mean() < off[120:180].mean()


def test_render_display_shape():
    assert render_display(np.random.default_rng(0).random((66, 88))).shape == (66, 88)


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


def test_coupling_fills_the_air_gap_under_the_probe():
    from deepussim.render.physics import couple_to_skin

    support = np.ones((60, 20), bool)
    sector = np.zeros((60, 20))
    sector[10:] = 0.5                          # skin at row 10, air gap above
    out = couple_to_skin(sector, support)
    assert np.allclose(out, 0.5)
    shadowed = render_display(sector, support=support)
    coupled = render_display(out, support=support)
    assert coupled[30:].mean() >= shadowed[30:].mean()
