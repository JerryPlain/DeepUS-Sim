#!/usr/bin/env python
"""Classifier two-sample test: can a linear probe on SAM2 features tell real from generated?

    python scripts/eval_c2st.py --sam2-ckpt $SAM2/sam2.1_hiera_small.pt \\
        --gen cut=data/rendered/cut/rendered_us.npz --gen physics=data/rendered/physics/rendered_us.npz

Real and generated frames are encoded with the frozen SAM2 encoder (the feature space the
downstream head sees); a logistic-regression probe is trained on 70 % and tested on 30 %.
Accuracy / AUC ~0.5 = indistinguishable; ~1.0 = a domain gap the segmenter can exploit. For comparison
the same probe is trained to tell real frames of the training sweeps from real frames of the held-out
sweeps: different places alone make some difference. Also writes a per-frame "looks generated"
probability, usable as a filter score.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from _common import FIGURES, real_frames, write_json
from deepussim.downstream.sam2_seg import encode_pooled, load_sam2_encoder
from deepussim.eval.confidence import separation_auc


def probe(X0: np.ndarray, X1: np.ndarray, rng: np.random.Generator) -> tuple[float, float, np.ndarray]:
    """Held-out accuracy and AUC of a linear probe that tells ``X1`` from ``X0``, and P(class 1) of every ``X1``."""
    X, y = np.concatenate([X0, X1]), np.r_[np.zeros(len(X0)), np.ones(len(X1))]
    X = torch.tensor((X - X.mean(0)) / (X.std(0) + 1e-6), dtype=torch.float32)
    perm = rng.permutation(len(X))
    tr, te = perm[: int(0.7 * len(X))], perm[int(0.7 * len(X)):]
    w, b = torch.zeros(X.shape[1], requires_grad=True), torch.zeros(1, requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=0.05, weight_decay=1e-3)
    yt = torch.tensor(y[tr], dtype=torch.float32)
    for _ in range(400):
        opt.zero_grad()
        F.binary_cross_entropy_with_logits(X[tr] @ w + b, yt).backward()
        opt.step()
    with torch.no_grad():
        p = torch.sigmoid(X @ w + b).numpy()
    pe = p[te]
    return float(((pe > 0.5) == y[te]).mean()), separation_auc(pe[y[te] == 1], pe[y[te] == 0]), p[len(X0):]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sam2-ckpt", required=True)
    ap.add_argument("--sam2-cfg", default="configs/sam2.1/sam2.1_hiera_s.yaml",
                    help="Hydra config name inside the sam2 package")
    ap.add_argument("--gen", action="append", required=True, metavar="NAME=rendered_us.npz|images.npy")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=FIGURES / "c2st")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    embed = load_sam2_encoder(args.sam2_cfg, args.sam2_ckpt, device)
    args.out.mkdir(parents=True, exist_ok=True)

    sets = {}
    for spec in args.gen:
        name, path = spec.split("=", 1)
        sets[name] = np.load(path) if path.endswith(".npy") else np.load(path)["generated_us"]
    n = max(len(g) for g in sets.values())
    real, elsewhere = (encode_pooled(embed, real_frames(n, held_out=h)[0], device) for h in (False, True))
    result = {}
    for name, feats in [("real frames of other sweeps", elsewhere)] + [(k, encode_pooled(embed, g, device))
                                                                      for k, g in sets.items()]:
        k = min(len(real), len(feats))
        acc, auc, p = probe(real[np.linspace(0, len(real) - 1, k).round().astype(int)], feats[:k],
                            np.random.default_rng(args.seed))
        result[name] = {"n_per_class": k, "held_out_accuracy": acc, "auc": auc}
        if name in sets:
            np.save(args.out / f"p_generated_{name}.npy", p)
        print(f"{name:28s} accuracy {acc:.3f}, AUC {auc:.3f}  (0.5 = cannot be told from the real training frames)")
    write_json(args.out / "c2st.json", result)


if __name__ == "__main__":
    main()
