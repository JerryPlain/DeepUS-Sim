#!/usr/bin/env python
"""GT-free quality of pseudo-US rendered at novel poses.

    python scripts/eval_novel_views.py --rendered data/rendered/cut/rendered_us.npz

Novel poses have no real frame to compare with (for that, see ``eval_renderer.py``). Instead:

  (A) realism      generated set vs real set (histogram / Nakagami W1, texture Frechet), each
                   next to its real-vs-real split floor;
  (B) input        is every novel CBCT cut like the cuts the renderer was trained on?
                   (Mahalanobis distance of texture features; threshold = train p99);
  (C) artifacts    share of frames with a bright far-field band (> real p95).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from _common import FIGURES, PAIRS, real_frames, write_json
from deepussim.calib import load_default_fan
from deepussim.eval.realism import (
    central_roi,
    far_field_excess,
    mahalanobis,
    realism_vs_real,
    texture_features,
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rendered", type=Path, required=True)
    ap.add_argument("--pairs", type=Path, default=PAIRS / "cbct", help="real US + training CBCT")
    ap.add_argument("--n-real", type=int, default=400)
    ap.add_argument("--out", type=Path, default=FIGURES / "novel_eval")
    args = ap.parse_args()

    rd = np.load(args.rendered, allow_pickle=True)
    gen, gen_cbct = np.asarray(rd["generated_us"], np.float32), np.asarray(rd["cbct_sector"], np.float32)
    real, real_cbct = (x.astype(np.float32) / 255.0 for x in real_frames(args.n_real, pairs=args.pairs))
    support = load_default_fan().support_mask()
    gmask, rmask = (np.broadcast_to(support, x.shape) for x in (gen, real))

    realism = realism_vs_real(gen, gmask, real, rmask)

    roi = central_roi(support)
    train_f = np.stack([texture_features(c, roi) for c in real_cbct])
    novel_f = np.stack([texture_features(c, roi) for c in gen_cbct])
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
