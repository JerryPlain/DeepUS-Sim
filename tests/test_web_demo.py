"""The browser demo carries its own copy of the physics model: its numbers have to be those of the package."""
import json
import re
from pathlib import Path

import numpy as np
import pytest

from deepussim.render.physics import COUPLING_DB, ECHO_DB, PhysicsParams

SIM_JS = (Path(__file__).resolve().parents[1] / "docs" / "demo" / "sim.js").read_text(encoding="utf-8")


def constant(name: str):
    return json.loads(re.search(rf"export const {name} = (.+?);\n", SIM_JS, re.S)[1])


@pytest.mark.parametrize("name, ours", [("ECHO_DB", ECHO_DB), ("COUPLING_DB", COUPLING_DB)])
def test_measured_curves(name, ours):
    assert np.array_equal(constant(name), ours)


def test_default_parameters():
    p = PhysicsParams()
    js = dict(re.findall(r"^  (\w+): ([-\d.]+),", re.search(r"DEFAULT_PARAMS = \{(.+?)\};", SIM_JS, re.S)[1], re.M))
    ours = {"freq": p.freq_mhz, "atten": p.atten_db_cm_mhz, "tgc": p.tgc_db_cm, "reflect": p.reflect_scale,
            "shadow": p.shadow_scale, "speckle": p.speckle_db, "gain": 0.0, "range": p.dynamic_range_db}
    assert {k: float(v) for k, v in js.items()} == ours
    assert constant("GAIN_DB") == p.gain_db


def test_same_samples_along_the_beam():
    """The echo of an interface depends on the distance between the samples."""
    import inspect

    from deepussim.render.physics import render_display

    assert int(re.search(r"nAx = (\d+)", SIM_JS)[1]) == inspect.signature(render_display).parameters["n_ax"].default
