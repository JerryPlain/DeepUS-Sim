#!/usr/bin/env python
"""Classifier two-sample test: can a linear probe on SAM2 features tell real from generated?

    python scripts/eval_c2st.py --sam2-ckpt $SAM2/sam2.1_hiera_small.pt \\
        --gen data/rendered/cut/rendered_us.npz

Real and generated frames are encoded with the frozen SAM2 encoder (the feature space the
downstream head sees); a logistic-regression probe is trained on 70 % and tested on 30 %.
Accuracy / AUC ~0.5 = indistinguishable; ~1.0 = a domain gap the segmenter can exploit. Also
writes a per-frame "looks generated" probability, usable as a filter score.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from _common import FIGURES, LIVER_SEG, write_json
from deepussim.downstream.sam2_seg import encode_pooled, load_sam2_encoder
from deepussim.eval.confidence import separation_auc


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sam2-ckpt", required=True)
    ap.add_argument("--sam2-cfg", default="configs/sam2.1/sam2.1_hiera_s.yaml",
                    help="Hydra config name inside the sam2 package")
    ap.add_argument("--real", type=Path, default=LIVER_SEG / "train" / "images.npy")
    ap.add_argument("--gen", type=Path, required=True, help="rendered_us.npz or images.npy")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=FIGURES / "c2st")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(args.seed)
    gen = np.load(args.gen) if args.gen.suffix == ".npy" else np.load(args.gen)["generated_us"]
    real = np.load(args.real)
    n = min(len(real), len(gen))
    real = real[rng.permutation(len(real))[:n]]

    embed = load_sam2_encoder(args.sam2_cfg, args.sam2_ckpt, device)
    Xr, Xg = encode_pooled(embed, real, device), encode_pooled(embed, gen, device)
    X = np.concatenate([Xr, Xg])
    y = np.r_[np.zeros(len(Xr)), np.ones(len(Xg))]
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xs = (X - mu) / sd
    perm = rng.permutation(len(Xs))
    tr, te = perm[: int(0.7 * len(Xs))], perm[int(0.7 * len(Xs)):]

    w = torch.zeros(Xs.shape[1], requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=0.05, weight_decay=1e-3)
    Xt, yt = torch.tensor(Xs[tr], dtype=torch.float32), torch.tensor(y[tr], dtype=torch.float32)
    for _ in range(400):
        opt.zero_grad()
        F.binary_cross_entropy_with_logits(Xt @ w + b, yt).backward()
        opt.step()
    with torch.no_grad():
        pe = torch.sigmoid(torch.tensor(Xs[te], dtype=torch.float32) @ w + b).numpy()
        p_gen = torch.sigmoid(torch.tensor((Xg - mu) / sd, dtype=torch.float32) @ w + b).numpy()
    acc = float(((pe > 0.5) == y[te]).mean())
    auc = separation_auc(pe[y[te] == 1], pe[y[te] == 0])

    args.out.mkdir(parents=True, exist_ok=True)
    np.save(args.out / "p_generated.npy", p_gen)
    write_json(args.out / "c2st.json", {"n_per_class": n, "held_out_accuracy": acc, "auc": auc,
                                        "gen": str(args.gen)})
    print(f"C2ST held-out accuracy {acc:.3f}, AUC {auc:.3f}  (0.5 = indistinguishable)")


if __name__ == "__main__":
    main()
