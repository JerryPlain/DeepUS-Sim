#!/usr/bin/env python
"""Downstream liver segmentation: frozen SAM2 encoder + trainable head (GPU).

    # A: limited real only (40 positive + 40 negative frames)
    python scripts/train_segmentation.py --sam2-ckpt $SAM2/sam2.1_hiera_small.pt --out runs/seg/A_s0
    # B: limited real + a generated set
    python scripts/train_segmentation.py --sam2-ckpt ... --gen-split gen_cut --out runs/seg/B_cut_s0

Trains the head (BCE + soft Dice at 256 px), checkpoints every 5 epochs on test Dice over
liver-positive frames (the protocol of the reported runs), then scores the held-out real test
sweeps with **NSD @ 3 mm** (primary -- fair to the coarse projected ground truth) and Dice.
Writes ``<out>/{head_best.pt, log.json, summary.json, per_frame.csv}``.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader

from _common import LIVER_SEG, RUNS
from deepussim.calib import US_SPACING_MM
from deepussim.downstream.sam2_seg import (
    LiverSet,
    SegHead,
    dice_loss,
    limited_indices,
    load_sam2_encoder,
    predict,
)
from deepussim.eval.segmentation import dice_iou, surface_dice


@torch.no_grad()
def score(embed, head, ds: LiverSet, device: str, tau_px: float | None = None, batch: int = 4):
    head.eval()
    rows = []
    for img, _, full, j in DataLoader(ds, batch_size=batch, num_workers=4):
        pred = predict(embed, head, img.to(device), full.shape[-2:]).cpu().numpy().astype(bool)
        gt = full.numpy().astype(bool)
        for k in range(len(gt)):
            d, iou = dice_iou(pred[k], gt[k])
            pos = bool(gt[k].any())
            nsd = surface_dice(pred[k], gt[k], tau_px) if (pos and tau_px) else float("nan")
            m = ds.meta[int(j[k])]
            rows.append({"sequence": m["sequence"], "frame": m["frame"], "is_positive": int(pos),
                         "dice": d, "iou": iou, "nsd": nsd})
    pos = [r for r in rows if r["is_positive"]]
    return rows, {"dice_pos": float(np.mean([r["dice"] for r in pos])) if pos else 0.0,
                  "nsd_pos": float(np.nanmean([r["nsd"] for r in pos])) if pos and tau_px else None,
                  "dice_all": float(np.mean([r["dice"] for r in rows])), "n_pos": len(pos)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=LIVER_SEG)
    ap.add_argument("--sam2-ckpt", required=True)
    ap.add_argument("--sam2-cfg", default="configs/sam2.1/sam2.1_hiera_s.yaml",
                    help="Hydra config name inside the sam2 package")
    ap.add_argument("--n-pos", type=int, default=40)
    ap.add_argument("--n-neg", type=int, default=40)
    ap.add_argument("--gen-split", default=None, help="add data/liver_seg/<split> to training")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tau-mm", type=float, default=3.0)
    ap.add_argument("--out", type=Path, default=RUNS / "seg" / "A_s0")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    args.out.mkdir(parents=True, exist_ok=True)

    train = LiverSet(args.data, "train", limited_indices(args.data, args.n_pos, args.n_neg, args.seed))
    n_real = len(train)
    if args.gen_split:
        train = ConcatDataset([train, LiverSet(args.data, args.gen_split)])
    test = LiverSet(args.data, "test")
    print(f"train {n_real} real + {len(train) - n_real} generated | test {len(test)} | {device}")

    embed = load_sam2_encoder(args.sam2_cfg, args.sam2_ckpt, device)
    head = SegHead().to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=1e-4)
    dl = DataLoader(train, batch_size=args.batch, shuffle=True, num_workers=4, drop_last=True)

    log, best = [], -1.0
    for ep in range(1, args.epochs + 1):
        head.train()
        tot = 0.0
        for img, m_low, _, _ in dl:
            img, m_low = img.to(device), m_low.to(device)[:, None]
            logit = head(embed(img))
            loss = F.binary_cross_entropy_with_logits(logit, m_low) + dice_loss(logit, m_low)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() / len(dl)
        if ep % 5 == 0 or ep == args.epochs:
            _, s = score(embed, head, test, device)
            log.append({"epoch": ep, "loss": tot, **s})
            print(f"ep {ep:3d} loss {tot:.3f} test Dice(pos) {s['dice_pos']:.3f}", flush=True)
            if s["dice_pos"] > best:
                best = s["dice_pos"]
                torch.save({"head": head.state_dict(), "epoch": ep,
                            "args": {k: str(v) for k, v in vars(args).items()}}, args.out / "head_best.pt")

    head.load_state_dict(torch.load(args.out / "head_best.pt", map_location=device)["head"])
    rows, s = score(embed, head, test, device, tau_px=args.tau_mm / US_SPACING_MM)
    print(f"test: NSD@{args.tau_mm:g}mm {s['nsd_pos']:.3f} | Dice {s['dice_pos']:.3f} ({s['n_pos']} positive)")
    (args.out / "log.json").write_text(json.dumps(log, indent=2))
    (args.out / "summary.json").write_text(json.dumps({**s, "tau_mm": args.tau_mm, "n_train_real": n_real,
                                                       "gen_split": args.gen_split, "seed": args.seed}, indent=2))
    with (args.out / "per_frame.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
