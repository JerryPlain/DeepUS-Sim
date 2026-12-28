#!/usr/bin/env python
"""Physics realism: is the deep-field confidence of generated US like real US?

    python scripts/eval_physics_realism.py \\
        --gen cut=data/rendered/cut/rendered_us.npz \\
        --gen physics=data/rendered/physics/rendered_us.npz \\
        --gen physics-refined=data/rendered/physics-refined/rendered_us.npz

Real US darkens with depth (attenuation, shadowing), so its random-walk confidence is low in
the deep half of the fan. For each generated set the AUC of real-vs-generated deep-field
confidence is reported: 0.5 = indistinguishable (realistic physics), 1.0 = trivially separable.
The AUC is a rank statistic and cannot see mode collapse, so the across-frame diversity of every
set is reported next to it (a collapsed generator scores far below real US). Neither number says
whether the right anatomy is drawn: that is what ``eval_renderer.py`` measures.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from _common import FIGURES, real_frames, write_json
from deepussim.eval.confidence import frame_confidence_scores, separation_auc
from deepussim.eval.realism import frame_diversity


def one(image: np.ndarray) -> float:
    return frame_confidence_scores(image)[1]


def deep_conf(images: np.ndarray, pool: ProcessPoolExecutor) -> np.ndarray:
    return np.array(list(pool.map(one, images, chunksize=4)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--real", type=Path, default=None, help=".npy stack of real US frames (default: the training sweeps)")
    ap.add_argument("--n-real", type=int, default=240)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--gen", action="append", required=True, metavar="NAME=rendered_us.npz|images.npy")
    ap.add_argument("--out", type=Path, default=FIGURES / "physics_realism")
    args = ap.parse_args()

    pool = ProcessPoolExecutor(args.jobs)
    if args.real is None:
        real = real_frames(args.n_real)[0]
    else:
        real = np.load(args.real)
        real = real[np.random.default_rng(0).permutation(len(real))[: args.n_real]]
    r_deep = deep_conf(real, pool)
    res = {"real": {"deep_conf_mean": float(np.nanmean(r_deep)), "diversity": frame_diversity(real)}}
    scores = {"real": r_deep}
    for spec in args.gen:
        name, path = spec.split("=", 1)
        imgs = np.load(path) if path.endswith(".npy") else np.load(path)["generated_us"]
        g = deep_conf(imgs, pool)
        scores[name] = g
        res[name] = {"deep_conf_mean": float(np.nanmean(g)), "auc_vs_real": separation_auc(g, r_deep),
                     "diversity": frame_diversity(imgs)}
        print(f"{name:16s} deep-conf {np.nanmean(g):.3f}  AUC vs real {res[name]['auc_vs_real']:.3f}"
              f"  diversity {res[name]['diversity']:.3f}")
    print(f"{'real':16s} deep-conf {np.nanmean(r_deep):.3f}  diversity {res['real']['diversity']:.3f}")

    args.out.mkdir(parents=True, exist_ok=True)
    write_json(args.out / "physics_realism.json", res)
    np.savez(args.out / "deep_conf_scores.npz", **scores)

    plot(scores, res, args.out / "physics_realism")


NAMES = {"cut": "CUT", "physics": "physics", "physics-refined": "physics-refined"}


def plot(scores: dict, res: dict, out: Path) -> None:
    """Real vs generated deep-field confidence; the legend carries each AUC."""
    from deepussim.viz.style import PALETTE, C, figure, save

    fig, ax = figure(width="column", height=1.9)
    hi = max(np.nanpercentile(v, 99.5) for v in scores.values()) * 1.1
    bins = np.linspace(0, hi, 45)
    real = scores["real"][~np.isnan(scores["real"])]
    ax.hist(real, bins=bins, density=True, color=C["grey"], label="real US")
    for color, (name, s) in zip(PALETTE, [(k, v) for k, v in scores.items() if k != "real"]):
        ax.hist(s[~np.isnan(s)], bins=bins, density=True, histtype="step", lw=1.2, color=color,
                label=f"{NAMES.get(name, name)} (AUC {res[name]['auc_vs_real']:.2f})")
    ax.set_xlim(0, hi)
    ax.set_xlabel("deep-field confidence")
    ax.set_ylabel("density")
    ax.legend(loc="upper right", handlelength=1.2)
    save(fig, out)


if __name__ == "__main__":
    main()
