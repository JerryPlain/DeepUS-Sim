#!/usr/bin/env python
"""The results figure of the README (PDF + PNG), from the evaluation outputs.

    (a) does a generated frame show the anatomy of its own real frame? Five held-out sweeps per renderer;
        grey: a real picture from nearby, and three controls (``scripts/eval_renderer.py``)
    (b) deep-field confidence of real US and of each renderer on the novel views, with the
        real-vs-generated AUC (``scripts/eval_physics_realism.py``)
    (c) liver segmentation on real test frames, trained on 80 real frames, on these and the frames of a
        renderer, or on the generated frames alone; one mark per seed. Grey: one mask for every picture, what a
        network reaches that sees nothing (``scripts/train_segmentation.py``, with and without ``--no-real``)

    python scripts/plot_results.py --out docs/assets/results
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from deepussim.eval.confidence import separation_auc
from deepussim.viz.style import TYPE, C, figure, save

#: name in renderer_eval.json -> label, colour
ANATOMY = {"nearest recorded picture": ("nearest recorded picture", C["grey"]),
           "physics, denser = brighter": ("physics, denser = brighter", C["grey"]),
           "CUT, unpaired": ("CUT, unpaired", C["grey"]), "CUT, old calibration": ("CUT, old calibration", C["grey"]),
           "physics, measured echo": ("physics", C["red"]), "CUT": ("CUT", C["ours"]), "physics-refined": ("physics-refined", C["green"])}
RENDERERS = [("cut", "CUT", C["ours"]), ("physics", "physics", C["red"]),
             ("physics-refined", "physics-refined", C["green"])]
SPLITS = {"cut": "gen_cut", "physics": "gen_phys", "physics-refined": "gen_physref"}
ARMS = [("A_n80", "80 real frames", C["dark"])] + [(SPLITS[key] + "_n80", f"real + {name}", color) for key, name, color in RENDERERS] + \
       [(SPLITS[key] + "_only", f"{name} alone", color) for key, name, color in RENDERERS]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--renderer-eval", type=Path, default=Path("figures/renderer_eval/renderer_eval.json"))
    ap.add_argument("--realism", type=Path, default=Path("figures/physics_realism"))
    ap.add_argument("--seg", type=Path, default=Path("runs/seg"))
    ap.add_argument("--out", type=Path, default=Path("docs/assets/results"))
    args = ap.parse_args()

    fig, axes = figure(3, 1, width="text", height=2.3, gridspec_kw={"width_ratios": [1.1, 1.1, 1.2], "wspace": 0.05})

    # (a) the anatomy: a dot per held-out sweep, filled for the frame's own real picture, open for another one
    ax = axes[0]
    table = json.loads(args.renderer_eval.read_text())["renderers"]
    rows = [k for k in ANATOMY if k in table]
    for i, key in zip(range(len(rows))[::-1], rows):
        color = ANATOMY[key][1]
        for which in ("other", "own"):
            v = np.array(list(table[key]["anatomy"][which].values()))
            ax.scatter(v, np.full(len(v), i), s=9, facecolor=color if which == "own" else "white", edgecolor=color, lw=0.6, zorder=3)
            if which == "own":
                ax.plot([v.mean()] * 2, [i - 0.33, i + 0.33], color=C["dark"], lw=1.1, zorder=4)
    ax.axvline(0, color=C["dark"], lw=0.5)
    ax.set_yticks(range(len(rows))[::-1], [ANATOMY[k][0] for k in rows], fontsize=TYPE["tiny"])
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.set_xlabel("correlation with its own real frame\n(open: with another real frame)")
    ax.set_title("(a) the right anatomy", loc="left")

    # (b) deep-field confidence: real US darkens with depth
    ax = axes[1]
    s = np.load(args.realism / "deep_conf_scores.npz")
    top = max(np.nanpercentile(s[k], 99.5) for k in s.files) * 1.05
    bins = np.linspace(0.0, top, 39)
    ax.hist(s["real"], bins=bins, color=C["grey"], alpha=0.7, density=True, label="real US")
    for key, name, color in RENDERERS:
        if key in s.files:
            ax.hist(s[key], bins=bins, histtype="step", lw=1.1, color=color, density=True,
                    label=f"{name} ({separation_auc(s[key], s['real']):.2f})")
    ax.set_xlabel("deep-field confidence")
    ax.set_ylabel("density")
    ax.set_xlim(0, top)
    ax.set_ylim(0, None)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2, fontsize=TYPE["tiny"],
              handlelength=1.2, columnspacing=1.0, title="real-vs-generated AUC (0.5 = indistinguishable)",
              title_fontsize=TYPE["tiny"])
    ax.set_title("(b) depth attenuation (novel views)", loc="left")

    # (c) segmentation: a mark per seed, circles for the overlap, squares for the border
    ax = axes[2]
    runs = {arm: [json.loads(r.read_text()) for r in sorted(args.seg.glob(f"{arm}_s[0-9]*/summary.json"))] for arm, _, _ in ARMS}
    seeds = max(map(len, runs.values()))
    runs["floor"] = [json.loads((args.seg / "floor.json").read_text())]
    rows = [row for row in ARMS + [("floor", "one mask for every picture", C["grey"])] if runs[row[0]]]
    for key, marker, label, lift in (("dice_pos", "o", "Dice", 0.17), ("nsd_pos", "s", "NSD at 3 mm", -0.17)):
        ax.axvline(runs["floor"][0][key], color=C["grey"], lw=0.6, zorder=1)
        for i, (arm, _, color) in zip(range(len(rows))[::-1], rows):
            v = np.array([r[key] for r in runs[arm]])
            ax.scatter(v, np.full(len(v), i + lift), s=9, marker=marker, facecolor=color if marker == "o" else "white", edgecolor=color,
                       lw=0.6, zorder=3, label=label if arm == "A_n80" else None)
            if len(v) > 1:
                ax.plot([v.mean()] * 2, [i + lift - 0.2, i + lift + 0.2], color=C["dark"], lw=1.1, zorder=4)
    ax.set_yticks(range(len(rows))[::-1], [name for _, name, _ in rows], fontsize=TYPE["tiny"])
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.set_xlabel("score on real test frames")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2, fontsize=TYPE["tiny"], handletextpad=0.1)
    ax.set_title(f"(c) liver segmentation, {seeds} seeds", loc="left")
    save(fig, args.out)
    print(f"wrote {args.out}.pdf / .png")


if __name__ == "__main__":
    main()
