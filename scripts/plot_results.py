#!/usr/bin/env python
"""The results figure of the README (PDF + PNG), from the evaluation outputs.

    (a) renderer fidelity on registered real frames: paired vs unpaired CUT
        (``scripts/eval_renderer.py``)
    (b) deep-field confidence of real US and of each renderer on the novel views, with the
        real-vs-generated AUC (``scripts/eval_physics_realism.py``)
    (c) liver segmentation on real test frames, trained on 80 real frames alone or with each
        renderer's generated frames, one dot per seed (``scripts/train_segmentation.py``)

    python scripts/plot_results.py --out docs/assets/results
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from deepussim.viz.style import TYPE, C, figure, save

RENDERERS = [("cut", "CUT", C["ours"]), ("physics", "physics", C["red"]),
             ("physics-refined", "physics-refined", C["green"])]
ARMS = [("A", "real\nonly", C["dark"]), ("gen_cut", "+CUT", C["ours"]), ("gen_phys", "+physics", C["red"]),
        ("gen_physref", "+physics-\nrefined", C["green"])]


def auc(neg: np.ndarray, pos: np.ndarray) -> float:
    """Probability that a generated score exceeds a real one (ties count half)."""
    diff = pos[:, None] - neg[None, :]
    return float(np.mean(diff > 0) + 0.5 * np.mean(diff == 0))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--renderer-eval", type=Path, default=Path("figures/renderer_eval/renderer_eval.json"))
    ap.add_argument("--realism", type=Path, default=Path("figures/physics_realism"))
    ap.add_argument("--seg", type=Path, default=Path("runs/seg"))
    ap.add_argument("--out", type=Path, default=Path("docs/assets/results"))
    args = ap.parse_args()

    fig, axes = figure(3, 1, width="text", height=1.95,
                       gridspec_kw={"width_ratios": [1.0, 1.25, 1.15], "wspace": 0.12})

    # (a) paired vs unpaired on registered frames; per metric the longer bar is scaled to 1
    ax = axes[0]
    m = json.loads(args.renderer_eval.read_text())["methods"]
    metrics = [("ssim", "SSIM", True, "{:.2f}"), ("psnr", "PSNR (dB)", True, "{:.1f}"),
               ("hist_w1", "histogram $W_1$", False, "{:.3f}"), ("nakagami_w1", "Nakagami $W_1$", False, "{:.3f}"),
               ("texture_frechet", "texture FD", False, "{:.0f}")]
    y = np.arange(len(metrics))[::-1]
    for k, (key, _, _, fmt) in enumerate(metrics):
        vals = {"paired": m["paired"][key], "unpaired": m["unpaired"][key]}
        top = max(vals.values())
        for off, (method, color, ink) in zip((0.19, -0.19), (("paired", C["ours"], C["ours"]),
                                                            ("unpaired", C["grey"], "#7a7a7a"))):
            w = vals[method] / top
            ax.barh(y[k] + off, w, height=0.34, color=color, label=method if k == 0 else None)
            ax.text(w + 0.03, y[k] + off, fmt.format(vals[method]), va="center", fontsize=TYPE["tiny"], color=ink)
    ax.set_yticks(y, [n + (r" $\uparrow$" if h else r" $\downarrow$") for _, n, h, _ in metrics])
    ax.set_xlim(0, 1.38)
    ax.set_ylim(-0.6, len(metrics) - 0.4)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.grid(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2, fontsize=TYPE["tiny"], handlelength=1.0,
              columnspacing=1.0)
    ax.set_title("(a) paired vs. unpaired CUT", loc="left")

    # (b) deep-field confidence: real US darkens with depth
    ax = axes[1]
    s = np.load(args.realism / "deep_conf_scores.npz")
    bins = np.linspace(0.0, 0.38, 39)
    ax.hist(s["real"], bins=bins, color=C["grey"], alpha=0.7, density=True, label="real US")
    for key, name, color in RENDERERS:
        a = auc(s["real"], s[key])
        ax.hist(s[key], bins=bins, histtype="step", lw=1.1, color=color, density=True,
                label=f"{name} ({a:.2f})")
    ax.set_xlabel("deep-field confidence")
    ax.set_ylabel("density")
    ax.set_xlim(0, 0.38)
    ax.set_ylim(0, None)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2, fontsize=TYPE["tiny"],
              handlelength=1.2, columnspacing=1.0, title="real-vs-generated AUC (0.5 = indistinguishable)",
              title_fontsize=TYPE["tiny"])
    ax.set_title("(b) depth attenuation (novel views)", loc="left")

    # (c) segmentation: real only vs + generated, every seed
    ax = axes[2]
    rng = np.random.default_rng(0)
    for i, (arm, _, color) in enumerate(ARMS):
        runs = sorted(args.seg.glob(f"{arm}_s*/summary.json"))
        dice = np.array([json.loads(r.read_text())["dice_pos"] for r in runs])
        nsd = np.array([json.loads(r.read_text())["nsd_pos"] for r in runs])
        for j, (v, mk) in enumerate(((dice, "o"), (nsd, "s"))):
            x = i + (j - 0.5) * 0.34
            ax.scatter(x + rng.uniform(-0.05, 0.05, len(v)), v, s=11, marker=mk, color=color,
                       edgecolor="white", lw=0.4, zorder=3)
            ax.plot([x - 0.12, x + 0.12], [v.mean()] * 2, color=color, lw=1.2, zorder=4)
    ax.axhspan(*(lambda d: (d.min(), d.max()))(np.array([json.loads(r.read_text())["dice_pos"]
               for r in sorted(args.seg.glob("A_s*/summary.json"))])), color=C["grey"], alpha=0.25, lw=0)
    ax.set_xticks(range(len(ARMS)), [n for _, n, _ in ARMS], fontsize=TYPE["tiny"])
    ax.tick_params(axis="x", length=0, pad=3)
    ax.set_ylabel("liver score (test)")
    ax.set_ylim(0.275, 0.505)
    ax.text(len(ARMS) - 0.5, 0.488, "Dice (circles)", fontsize=TYPE["tiny"], color="#555555", ha="right")
    ax.text(len(ARMS) - 0.5, 0.288, "NSD@3 mm (squares)", fontsize=TYPE["tiny"], color="#555555", ha="right")
    ax.set_xlim(-0.5, len(ARMS) - 0.5)
    ax.set_title("(c) liver segmentation, 3 seeds", loc="left")
    save(fig, args.out)
    print(f"wrote {args.out}.pdf / .png")


if __name__ == "__main__":
    main()
