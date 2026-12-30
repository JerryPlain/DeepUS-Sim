#!/usr/bin/env python
"""How many labelled images are the simulated ones worth? The learning curve of the liver segmentation (PDF + PNG + JSON).

One curve for real frames alone, one for the same frames with the simulated ones added, over the number of labelled real
frames; both arms of a seed get the same real frames, so they are compared seed by seed.

    (a) the moment to stop is picked on two more labelled sweeps
    (b) no further labels: every head trains for the same number of steps, and its last state is scored

    python scripts/plot_learning_curve.py --seg runs/seg_few --out docs/assets/few_labels

The 95 % intervals of the differences come from a bootstrap over the seeds and over the test sweeps.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

from deepussim.viz.style import TYPE, C, figure, save

SCORES = ("dice", "nsd", "dice_last", "nsd_last")
PANELS = (("dice", "(a) two more labelled sweeps pick when to stop"), ("dice_last", "(b) no further labels"))


def load(folder: Path, arm: str, n: int) -> tuple[list[int], np.ndarray, np.ndarray]:
    """``seeds``, the scores ``(seed, picture, score)`` on the pictures with a liver, and the sweep of every picture."""
    runs = {int(re.search(r"_s(\d+)$", p.name)[1]): p for p in folder.glob(f"{arm}_n{n}_s*")}
    table = []
    for seed in sorted(runs):
        rows = [r for r in csv.DictReader((runs[seed] / "per_frame.csv").open()) if r["is_positive"] == "1"]
        table.append([[float(r[k]) for k in SCORES] for r in rows])
    return sorted(runs), np.array(table), np.array([r["sequence"] for r in rows])


def resample(rng: np.random.Generator, sweeps: np.ndarray, seeds: int, times: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Seeds and pictures of every bootstrap draw; the pictures of a sweep stay together, for they are nearly the same."""
    groups = [np.flatnonzero(sweeps == s) for s in np.unique(sweeps)]
    return [(rng.integers(0, seeds, seeds), np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))]))
            for _ in range(times)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seg", type=Path, default=Path("runs/seg_few"))
    ap.add_argument("--arm", default="gen_physref", help="the simulated frames that are added")
    ap.add_argument("--draws", type=int, default=4000)
    ap.add_argument("--out", type=Path, default=Path("docs/assets/few_labels"))
    args = ap.parse_args()

    numbers = sorted({int(re.search(r"_n(\d+)_s", p.name)[1]) for p in args.seg.glob("A_n*_s*")})
    result = {"arm": args.arm, "floor": json.loads((args.seg / "floor.json").read_text()), "numbers": numbers, "scores": {}}
    data = {}
    for n in numbers:
        (seeds, real, sweeps), (same, both, _) = load(args.seg, "A", n), load(args.seg, args.arm, n)
        if seeds != same:
            raise SystemExit(f"{n} real frames: the arms have different seeds ({seeds} and {same})")
        data[n] = real, both
    draws = resample(np.random.default_rng(0), sweeps, len(seeds), args.draws)
    result |= {"seeds": seeds, "pictures": len(sweeps), "sweeps": len(np.unique(sweeps))}
    for k, score in enumerate(SCORES):
        rows = []
        for n in numbers:
            real, both = (x[..., k] for x in data[n])
            gain = [(both - real)[np.ix_(s, p)].mean() for s, p in draws]
            rows.append({"n_real": n, "real": real.mean(1).tolist(), "with_simulated": both.mean(1).tolist(),
                         "gain": float((both - real).mean()), "gain_95": np.percentile(gain, [2.5, 97.5]).tolist(),
                         "seeds_better": int(((both - real).mean(1) > 0).sum())})
            r = rows[-1]
            print(f"{score:9s} {n:3d} real frames: {np.mean(r['real']):.3f} -> {np.mean(r['with_simulated']):.3f}   "
                  f"{r['gain']:+.3f} [{r['gain_95'][0]:+.3f}, {r['gain_95'][1]:+.3f}]   better in {r['seeds_better']} of {len(seeds)}")
        result["scores"][score] = rows

    fig, axes = figure(2, 1, width="text", height=2.35, sharey=True)
    for ax, (score, title) in zip(axes, PANELS):
        rows = result["scores"][score]
        ax.axhline(result["floor"]["dice_pos"], color=C["grey"], lw=0.9, ls=(0, (4, 2)), label="one fixed mask, no network")
        for key, name, color, shift in (("real", "real images alone", C["dark"], 0.965), ("with_simulated", "with 216 simulated images", C["green"], 1.035)):
            values = np.array([r[key] for r in rows])
            x = np.array(numbers) * shift
            ax.scatter(np.repeat(x, len(seeds)), values.ravel(), s=5, color=color, alpha=0.35, lw=0, zorder=2)
            ax.plot(x, values.mean(1), color=color, lw=1.3, marker="o", ms=4.5, markeredgecolor="white", markeredgewidth=0.6, zorder=3, label=name)
        ax.set_xscale("log")
        ax.set_xticks(numbers, [str(n) for n in numbers])
        ax.minorticks_off()
        ax.set_xlabel("labelled real images to learn from")
        ax.set_title(title, loc="left")
    axes[0].set_ylabel("Dice on real test images")
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=3, loc="outside lower center", fontsize=TYPE["small"])
    save(fig, args.out)
    args.out.with_suffix(".json").write_text(json.dumps(result, indent=1) + "\n")
    print(f"wrote {args.out}.pdf / .png / .json")


if __name__ == "__main__":
    main()
