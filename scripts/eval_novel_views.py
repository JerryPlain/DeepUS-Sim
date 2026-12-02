#!/usr/bin/env python
"""GT-free quality of pseudo-US rendered at novel poses.

    python scripts/eval_novel_views.py --rendered data/rendered/cut/rendered_us.npz

Novel poses have no paired real frame, so fidelity metrics do not apply. Instead:

  (A) realism      generated set vs real set (histogram / Nakagami W1, texture Frechet), each
                   next to its real-vs-real split floor;
  (B) input        is every novel CBCT sector inside the manifold the renderer was trained on?
                   (Mahalanobis distance of texture features; threshold = train p99);
  (C) artifacts    share of frames with a bright far-field band (> real p95).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from _common import FIGURES, PAIRS, write_json
from deepussim.eval.realism import (
    central_roi,
    fan_masks,
    far_field_excess,
    mahalanobis,
    norm01,
    realism_vs_real,
    texture_features,
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rendered", type=Path, required=True)
    ap.add_argument("--pairs", type=Path, default=PAIRS, help="real US + training CBCT")
    ap.add_argument("--out", type=Path, default=FIGURES / "novel_eval")
    args = ap.parse_args()

    rd = np.load(args.rendered, allow_pickle=True)
    gen = np.asarray(rd["generated_us"], np.float32)
    gen_cbct = np.asarray(rd["cbct_sector"], np.float32)
    pr = np.load(args.pairs, allow_pickle=True)
    real = np.asarray(pr["us"], np.float32) / 255.0
    real_cbct = np.asarray(pr["cbct"], np.float32)
    gmask = fan_masks(np.stack([norm01(c) for c in gen_cbct]))
    rmask = fan_masks(real_cbct)

    realism = realism_vs_real(gen, gmask, real, rmask)

    roi = central_roi(rmask.mean(0) > 0.99)
    train_f = np.stack([texture_features(norm01(c), roi) for c in real_cbct])
    novel_f = np.stack([texture_features(norm01(c), roi) for c in gen_cbct])
    train_md, novel_md = mahalanobis(train_f, train_f), mahalanobis(novel_f, train_f)
    thr = float(np.percentile(train_md, 99))

    g_ex, r_ex = far_field_excess(gen, gmask), far_field_excess(real, rmask)
    art_thr = float(np.percentile(r_ex, 95))

    summary = {
        "n_novel": len(gen), "n_real": len(real),
        "A_realism": realism,
        "A_realism_ratio_to_floor": {k: realism[k] / realism[k + "_floor"]
                                     for k in ("hist_w1", "nakagami_w1", "texture_frechet")},
        "B_input_in_distribution": {"threshold_train_p99": thr,
                                    "fraction": float(np.mean(novel_md <= thr))},
        "C_far_field_artifact": {"real_p95": art_thr, "fraction": float(np.mean(g_ex > art_thr))},
    }
    write_json(args.out / "novel_eval.json", summary)
    for k, v in summary.items():
        print(k, v)


if __name__ == "__main__":
    main()
