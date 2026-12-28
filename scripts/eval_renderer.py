#!/usr/bin/env python
"""Do the renderers show the anatomy that is there? All of them on the held-out sweeps, next to the real frames.

    python scripts/eval_renderer.py --ckpt "CUT=runs/cut/generator.pt" \\
        --ckpt "CUT, unpaired=runs/cut_unpaired/generator.pt" \\
        --ckpt "CUT, old calibration=runs/cut_superseded/generator.pt@data/pairs/superseded" \\
        --ckpt "physics-refined=runs/physics_refined/generator.pt@data/pairs/physics"

``NAME=generator[@pairs]``: the folder of pairs whose ``source`` this generator was trained on (default: the CBCT cuts).
Three more rows need no training:

* *nearest recorded picture* renders nothing, it shows the real picture of another sweep whose view lies nearest. Where
  that view is less than 5 mm away, two real pictures of one place are compared: about the best score there can be;
* the physics model with the guess that denser tissue is brighter, and with the echo measured on real frames.

A GPU takes a few minutes; ``--every 8`` is a quick look on a CPU. What is measured:

* **anatomy** -- the measure that counts (:mod:`deepussim.eval.anatomy`): correlation with the frame's *own* real picture
  after the common look of the sweep is taken out, next to the same number for a real picture from elsewhere in the sweep;
* **similarity** -- the ordinary correlation, common look left in. It is high for unrelated frames too, so it proves little;
* **look** -- is the *set* of pictures like the real set? Grey values and speckle (Nakagami m), 0 = the same distribution.
  These numbers say nothing about whether the right thing is drawn in the right place.

Writes ``<out>/renderer_eval.json`` (the table), ``.npz`` (every frame) and the figure.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from _common import FIGURES, PAIRS, TEST_SEQUENCES, write_json
from deepussim.calib import load_default_fan
from deepussim.eval.anatomy import anatomy_correlation, intervals, nearest_views
from deepussim.eval.realism import nakagami_m, wasserstein
from deepussim.render.physics import PhysicsParams, render_display

NEAREST, NEAR_MM = "nearest recorded picture", 5.0
PHYSICS = {"physics, denser = brighter": PhysicsParams(echo_db=None), "physics, measured echo": PhysicsParams()}


class Look:
    """What a set of pictures looks like, frame by frame: grey values and speckle."""

    def __init__(self, support: np.ndarray):
        self.support = support
        self.at = np.flatnonzero(support)[:: max(1, int(support.sum()) // 400)]
        self.grey, self.m = [], []

    def add(self, images: np.ndarray, pool: ThreadPoolExecutor) -> None:
        self.grey += [im.ravel()[self.at] for im in images]
        self.m += list(pool.map(lambda im: nakagami_m(im, self.support), images))

    def distance(self, other: Look) -> dict[str, float]:
        return {"hist_w1": wasserstein(np.concatenate(self.grey), np.concatenate(other.grey)),
                "nakagami_w1": wasserstein(self.m, other.m)}


def load_renderers(specs: list[str], pairs: Path, twin: dict[int, int], pool: ThreadPoolExecutor, untrained: bool = True,
                   device: str | None = None) -> dict:
    """``{name: function}``. Each function takes indices into ``pairs`` and returns the pictures, ``(N, H, W)`` in [0, 1].

    ``specs`` are ``NAME=generator[@pairs]``; ``twin`` names the training frame with the nearest view for every index.
    """
    index, real, fan = np.load(pairs / "index.npz"), np.load(pairs / "us.npy", mmap_mode="r"), load_default_fan()
    support, renderers = fan.support_mask(), {}
    if untrained:
        renderers[NEAREST] = lambda at: np.stack([real[twin[i]] for i in at.tolist()]).astype(np.float32) / 255.0
        cuts = np.load(pairs / "source.npy", mmap_mode="r")
        for name, params in PHYSICS.items():
            renderers[name] = lambda at, p=params: np.stack(
                list(pool.map(lambda i: render_display(cuts[i] / 255.0, fan, p), at))).astype(np.float32)
    for spec in specs:
        from deepussim.render.neural import NeuralRenderer

        name, rest = spec.split("=", 1)
        path, _, own = rest.partition("@")
        own = Path(own or pairs)
        same = np.load(own / "index.npz")
        if not (np.array_equal(same["sweep"], index["sweep"]) and np.array_equal(same["frame"], index["frame"])):
            raise SystemExit(f"{own} does not hold the same frames as {pairs} (see build_pairs.py --frames-of)")
        source, net = np.load(own / "source.npy", mmap_mode="r"), NeuralRenderer(path, device)
        renderers[name] = lambda at, src=source, g=net: g.render_batch(np.stack([src[i] for i in at])) * support
    return renderers


def plot(table: dict, out: Path) -> None:
    """One row per renderer: every sweep a dot, filled for the frame's own real picture, open for another one."""
    from deepussim.viz.style import TYPE, C, figure, save

    names = list(table)
    y = np.arange(len(names))[::-1]
    fig, axes = figure(ncols=2, width="text", height=0.55 + 0.27 * len(names), sharey=True)
    for ax, key, title, note in ((axes[0], "similarity", "(a) ordinary similarity", "hardly tells the right frame from a wrong one"),
                                 (axes[1], "anatomy", "(b) anatomy only", "the common look of the sweep taken out")):
        for i, name in zip(y, names):
            color = C["grey"] if name == NEAREST else C["ours"]                            # real pictures, not ours
            for which, face in (("other", "white"), ("own", color)):
                v = list(table[name][key][which].values())
                ax.scatter(v, np.full(len(v), i), s=13, facecolor=face, edgecolor=color, lw=0.7, zorder=3 + (which == "own"),
                           label={"own": "its own real frame", "other": "another real frame"}[which] if i == 0 else None)
                ax.plot([np.mean(v)] * 2, [i - 0.3, i + 0.3], color=C["dark"] if which == "own" else C["grey"], lw=1.2, zorder=2)
        ax.axvline(0, color=C["dark"], lw=0.5)
        ax.set_title(title, loc="left")
        ax.set_xlabel(f"correlation with the real frame\n({note})")
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", visible=True)
    axes[0].set_yticks(y, names)
    axes[0].set_ylim(-0.6, len(names) - 0.4)
    axes[0].tick_params(axis="y", length=0)
    axes[0].legend(loc="upper left", bbox_to_anchor=(0.05, 1.0), fontsize=TYPE["small"], handletextpad=0.1)
    save(fig, out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", action="append", default=[], metavar="NAME=PATH[@PAIRS]")
    ap.add_argument("--pairs", type=Path, default=PAIRS / "cbct", help="the real frames and the CBCT cuts")
    ap.add_argument("--sweeps", nargs="+", default=list(TEST_SEQUENCES), help="no renderer may have been trained on them")
    ap.add_argument("--every", type=int, default=1, help="use every n-th frame")
    ap.add_argument("--only-given", action="store_true", help="leave out the rows that need no training")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", type=Path, default=FIGURES / "renderer_eval")
    args = ap.parse_args()

    index = np.load(args.pairs / "index.npz")
    parts = [np.flatnonzero(index["sweep"] == s)[:: args.every] for s in args.sweeps]
    real = np.load(args.pairs / "us.npy", mmap_mode="r")
    fan = load_default_fan()
    support = fan.support_mask()
    pool = ThreadPoolExecutor(args.jobs)

    held, train = np.concatenate(parts), np.flatnonzero(~np.isin(index["sweep"], args.sweeps))
    near, near_mm = nearest_views(index["poses"][held], index["poses"][train], fan)
    renderers = load_renderers(args.ckpt, args.pairs, dict(zip(held.tolist(), train[near].tolist())), pool,
                               untrained=not args.only_given, device=args.device)

    looks, table = Look(support), {}
    frames = {"sweep": index["sweep"][held], "frame": index["frame"][held], "nearest_mm": near_mm}
    for at in parts:
        looks.add(np.stack([real[i] for i in at]).astype(np.float32) / 255.0, pool)
    for name, render in renderers.items():
        look, row, each = Look(support), {k: {"own": {}, "other": {}} for k in ("anatomy", "similarity")}, []
        for sweep, at in zip(args.sweeps, parts):
            made, true = render(at), np.stack([real[i] for i in at]).astype(np.float32) / 255.0
            look.add(made, pool)
            for key, common in (("anatomy", False), ("similarity", True)):
                got = anatomy_correlation(made, true, support, common=common)
                for which, v in zip(("own", "other"), got):
                    row[key][which][sweep] = float(v.mean())
                if key == "anatomy":
                    each.append(np.stack(got))
        own, frames[f"{name}|other"] = np.concatenate(each, axis=1)
        frames[f"{name}|own"], close = own, near_mm < NEAR_MM
        sure = {which: intervals(dict(zip(args.sweeps, (e[k] for e in each)))) for k, which in enumerate(("own", "other"))}
        table[name] = {**row, "anatomy_interval_95": sure, "anatomy_near": float(own[close].mean()) if close.any() else None,
                       "look": look.distance(looks)}
        mean = {k: {w: np.mean(list(row[k][w].values())) for w in ("own", "other")} for k in row}
        print(f"{name:28s} anatomy {mean['anatomy']['own']:+.3f} [{sure['own']['all'][0]:+.2f}, {sure['own']['all'][1]:+.2f}] "
              f"(elsewhere {mean['anatomy']['other']:+.3f}, near a recorded view {own[close].mean() if close.any() else np.nan:+.3f})   similarity "
              f"{mean['similarity']['own']:.3f} (elsewhere {mean['similarity']['other']:.3f})   "
              + "  ".join(f"{k} {v:.3g}" for k, v in table[name]["look"].items()), flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    write_json(args.out / "renderer_eval.json", {"n_frames": len(held), "sweeps": args.sweeps, "near_mm": NEAR_MM,
                                                 "n_near": int((near_mm < NEAR_MM).sum()), "renderers": table})
    np.savez(args.out / "renderer_eval.npz", **frames)
    plot(table, args.out / "renderer_eval")


if __name__ == "__main__":
    main()
