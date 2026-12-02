#!/usr/bin/env python
"""Compare renderers on the LC2-paired real frames (fidelity + realism).

    python scripts/eval_renderer.py \\
        --ckpt paired=runs/cut_paired/generator.pt --ckpt unpaired=runs/cut_unpaired/generator.pt

The LC2 pairs are the only frames with per-frame ground truth, so both fidelity (masked
SSIM / PSNR / L1 vs the registered real frame) and set-level realism (histogram and Nakagami
Wasserstein, texture Frechet) are computed. Every metric casts one vote; the summary JSON
records the winner. Outputs: ``<out>/renderer_eval.{json,csv}`` + a figure.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from _common import FIGURES, PAIRS, write_json
from deepussim.eval.realism import (
    central_roi,
    fan_masks,
    frechet,
    nakagami_m,
    sample_pixels,
    ssim_psnr_l1,
    texture_features,
    wasserstein,
)
from deepussim.render.neural import NeuralRenderer

HIGHER = ("ssim", "psnr")
LOWER = ("l1", "hist_w1", "nakagami_w1", "texture_frechet")


def evaluate(real: np.ndarray, gen: np.ndarray, masks: np.ndarray, roi) -> tuple[dict, dict]:
    per = {k: [] for k in ("ssim", "psnr", "l1")}
    naka_g, naka_r, feat_g, feat_r = [], [], [], []
    for r, g, m in zip(real, gen, masks):
        for k, v in zip(("ssim", "psnr", "l1"), ssim_psnr_l1(r, g, m)):
            per[k].append(v)
        naka_g.append(nakagami_m(g, m))
        naka_r.append(nakagami_m(r, m))
        feat_g.append(texture_features(g, roi))
        feat_r.append(texture_features(r, roi))
    summary = {k: float(np.mean(v)) for k, v in per.items()}
    summary.update(
        hist_w1=wasserstein(sample_pixels(gen, masks, 200_000), sample_pixels(real, masks, 200_000)),
        nakagami_w1=wasserstein(naka_g, naka_r), nakagami_m=float(np.nanmean(naka_g)),
        texture_frechet=frechet(np.stack(feat_g), np.stack(feat_r)))
    return summary, per


def vote(summaries: dict) -> dict:
    wins = {m: 0 for m in summaries}
    for k in HIGHER + LOWER:
        vals = {m: s[k] for m, s in summaries.items()}
        wins[(max if k in HIGHER else min)(vals, key=vals.get)] += 1
    return wins


LABELS = {"ssim": r"SSIM $\uparrow$", "psnr": r"PSNR (dB) $\uparrow$", "l1": r"L1 $\downarrow$",
          "hist_w1": r"Histogram W$_1$ $\downarrow$", "nakagami_w1": r"Nakagami W$_1$ $\downarrow$",
          "texture_frechet": r"Texture FD $\downarrow$"}


def plot(summaries: dict, out: Path) -> None:
    from deepussim.viz.style import PALETTE, TYPE, figure, save

    keys = HIGHER + LOWER
    names = list(summaries)
    fig, axes = figure(ncols=len(keys), width="text", height=1.35)
    for ax, k in zip(axes, keys):
        vals = [summaries[m][k] for m in names]
        bars = ax.bar(range(len(names)), vals, width=0.7, color=PALETTE[:len(names)])
        ax.bar_label(bars, fmt=lambda v: f"{v:.0f}" if v >= 100 else f"{v:.3g}",
                     fontsize=TYPE["tiny"], padding=1.5)
        ax.set_xticks(range(len(names)), names)
        ax.set_title(LABELS[k])
        ax.set_ylim(0, max(vals) * 1.2)
        ax.tick_params(axis="x", length=0)
    save(fig, out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", type=Path, default=PAIRS)
    ap.add_argument("--ckpt", action="append", required=True, metavar="NAME=PATH")
    ap.add_argument("--out", type=Path, default=FIGURES / "renderer_eval")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    d = np.load(args.pairs, allow_pickle=True)
    src = np.asarray(d["source"] if "source" in d.files else d["cbct"], np.float32)
    cbct = np.asarray(d["cbct"], np.float32)
    real = np.asarray(d["us"], np.float32) / 255.0
    masks = fan_masks(cbct)
    roi = central_roi(masks.mean(0) > 0.99)

    summaries, rows = {}, []
    for spec in args.ckpt:
        name, path = spec.split("=", 1)
        gen = NeuralRenderer(path, args.device).render_batch(src)
        summaries[name], per = evaluate(real, gen, masks, roi)
        rows += [{"renderer": name, "pair_index": i, **{k: per[k][i] for k in per}}
                 for i in range(len(real))]
        print(name, {k: round(v, 4) for k, v in summaries[name].items()})

    wins = vote(summaries)
    print("votes:", wins)
    args.out.mkdir(parents=True, exist_ok=True)
    write_json(args.out / "renderer_eval.json", {"n_frames": len(real), "methods": summaries,
                                                 "real_nakagami_m": float(np.nanmean([nakagami_m(r, m) for r, m in zip(real, masks)])),
                                                 "votes": wins})
    with (args.out / "renderer_eval.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    plot(summaries, args.out / "renderer_eval")


if __name__ == "__main__":
    main()
