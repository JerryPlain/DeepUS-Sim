#!/usr/bin/env python
"""Does generated ultrasound help? Liver segmentation: frozen SAM2 encoder + a small head (GPU, minutes).

    python scripts/train_segmentation.py --sam2-ckpt $SAM2/sam2.1_hiera_small.pt --arms A gen_cut --seeds 0 1 2 3 4
    python scripts/train_segmentation.py --sam2-ckpt $SAM2/sam2.1_hiera_small.pt --arms gen_cut --no-real

* arm ``A`` trains on few real frames (40 with the liver, 40 without), the others on the same real frames plus one
  generated split of ``data/liver_seg`` (``scripts/build_liver_dataset.py``). The seed picks the real frames.
  ``--no-real`` trains on the generated split alone: the direct test of the simulation.
* Two of the ten training sweeps are set aside (the seed picks them, too): every head trains for the same number of
  steps, and the state that does best on *them* is kept.
* That state is scored once on the five test sweeps, which nothing was trained on: **NSD @ 3 mm** (primary -- fair to a
  projected ground truth) and Dice, over the frames that show the liver. The test scores in ``log.json`` are only
  watched; picking the best moment by them would flatter every arm.
* ``floor.json``: the score of one mask for every picture, the place where the liver usually is. All frames show one
  phantom from similar places, so that mask is not bad, and only what lies above its score has been seen in the picture.

The encoder is frozen, so every frame goes through it once. Writes ``<out>/<arm>_s<seed>/{head.pt, log.json,
summary.json, per_frame.csv}`` (``<arm>_only_s<seed>`` with ``--no-real``).
"""
from __future__ import annotations

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from _common import LIVER_SEG, RUNS, write_json
from deepussim.calib import US_SPACING_MM
from deepussim.downstream.sam2_seg import (
    LOSS_RES,
    LiverSet,
    limited_indices,
    load_sam2_encoder,
    predict,
    train_head,
)
from deepussim.eval.segmentation import dice_iou, surface_dice


def same_mask_for_all(train: np.ndarray, test: np.ndarray, tau_px: float, pool: ThreadPoolExecutor) -> dict:
    """How far does a network get that ignores the picture? Masks ``(N, H, W)`` that all show the liver.

    The mask covers the pixels that are liver in at least a certain share of the training frames, the share that fits the
    training frames best.
    """
    usual, shares = train.mean(0), np.arange(0.1, 0.9, 0.05)
    fit = [np.mean(list(pool.map(lambda m, one=usual >= share: dice_iou(one, m)[0], train))) for share in shares]
    share = shares[int(np.argmax(fit))]
    one = usual >= share
    return {"share": share, "dice_pos": np.mean(list(pool.map(lambda m: dice_iou(one, m)[0], test))),
            "nsd_pos": np.mean(list(pool.map(lambda m: surface_dice(one, m, tau_px), test)))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=LIVER_SEG)
    ap.add_argument("--sam2-ckpt", required=True)
    ap.add_argument("--sam2-cfg", default="configs/sam2.1/sam2.1_hiera_s.yaml",
                    help="Hydra config name inside the sam2 package")
    ap.add_argument("--arms", nargs="+", default=["A"], help="A (real only) and names of generated splits")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--no-real", action="store_true", help="train on the generated split alone")
    ap.add_argument("--n-pos", type=int, default=40)
    ap.add_argument("--n-neg", type=int, default=40)
    ap.add_argument("--val-sweeps", type=int, default=2, help="training sweeps set aside to pick the best state")
    ap.add_argument("--steps", type=int, default=800, help="the same for every arm; the few real frames alone are learned by heart after 100 to 200")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--tau-mm", type=float, default=3.0)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--out", type=Path, default=RUNS / "seg")
    args = ap.parse_args()
    if args.no_real and "A" in args.arms:
        ap.error("arm A consists of real frames: leave it out with --no-real")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    embed = load_sam2_encoder(args.sam2_cfg, args.sam2_ckpt, device)
    real = LiverSet(args.data, "train").encode(embed, device)
    test = LiverSet(args.data, "test").encode(embed, device)
    generated = {arm: LiverSet(args.data, arm).encode(embed, device) for arm in args.arms if arm != "A"}
    shape, gt = test.masks.shape[-2:], test.masks.astype(bool)
    positive = gt.any((1, 2))
    print(f"test {len(test)} real frames ({positive.sum()} with the liver) | "
          + ", ".join(f"{k}: {len(v)}" for k, v in generated.items()) + f" | {device}", flush=True)
    pool = ThreadPoolExecutor(args.jobs)

    def dice(pred):
        return np.array(list(pool.map(lambda k: dice_iou(pred[k], gt[k]), range(len(gt)))))

    seen = real.masks.astype(bool)
    floor = same_mask_for_all(seen[seen.any((1, 2))], gt[positive], args.tau_mm / US_SPACING_MM, pool)
    write_json(args.out / "floor.json", floor)
    print(f"the same mask for every picture: NSD@{args.tau_mm:g}mm {floor['nsd_pos']:.3f}   Dice {floor['dice_pos']:.3f}", flush=True)

    for arm in args.arms:
        name = arm + "_only" * args.no_real
        for seed in args.seeds:
            torch.manual_seed(seed)
            few, aside = (torch.from_numpy(x).to(device) for x in
                          limited_indices(args.data, args.n_pos, args.n_neg, seed, args.val_sweeps))
            aside = aside[real.low[aside].any((1, 2, 3))]                                  # judged where there is a liver
            parts = ([] if args.no_real else [(real.features[few], real.low[few])]) + \
                ([] if arm == "A" else [(generated[arm].features, generated[arm].low)])
            features, low = (torch.cat(x) for x in zip(*parts))
            n_real = 0 if args.no_real else len(few)
            log = []

            def score(step, loss, head, aside=aside, log=log):
                found, truth = torch.from_numpy(predict(head, real.features[aside], LOSS_RES)).to(device), real.low[aside, 0] > 0
                val = (2 * (found & truth).sum((1, 2)) / (found.sum((1, 2)) + truth.sum((1, 2)))).mean().item()
                on_test = float(dice(predict(head, test.features, shape))[positive, 0].mean()) if step % 200 == 0 else None
                log.append({"step": step, "loss": loss, "val_dice_pos": val, "test_dice_pos": on_test})
                return val

            head = train_head(features, low, args.steps, args.batch, args.lr, score)
            best = max(log, key=lambda r: r["val_dice_pos"])
            pred = predict(head, test.features, shape)
            d = dice(pred)
            nsd = np.full(len(gt), np.nan)
            hit = np.flatnonzero(positive)
            nsd[hit] = list(pool.map(lambda k, pred=pred: surface_dice(pred[k], gt[k], args.tau_mm / US_SPACING_MM), hit))
            summary = {"dice_pos": d[positive, 0].mean(), "nsd_pos": nsd[hit].mean(), "dice_all": d[:, 0].mean(),
                       "n_pos": int(positive.sum()), "tau_mm": args.tau_mm, "n_train_real": n_real,
                       "n_train_generated": len(features) - n_real, "arm": name, "seed": seed, "steps": args.steps,
                       "kept_step": best["step"], "val_dice_pos": best["val_dice_pos"],
                       "dice_pos_last_step": next(r["test_dice_pos"] for r in log[::-1] if r["test_dice_pos"] is not None)}
            print(f"{name:16s} seed {seed}: NSD@{args.tau_mm:g}mm {summary['nsd_pos']:.3f}   Dice {summary['dice_pos']:.3f}   "
                  f"(kept step {best['step']}, Dice {best['val_dice_pos']:.2f} on the sweeps set aside; test Dice on the way: "
                  + " ".join(f"{r['test_dice_pos']:.2f}" for r in log if r["test_dice_pos"] is not None) + ")", flush=True)

            out = args.out / f"{name}_s{seed}"
            write_json(out / "log.json", log)
            write_json(out / "summary.json", summary)
            torch.save({"head": head.state_dict(), "summary": summary}, out / "head.pt")
            with (out / "per_frame.csv").open("w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["sequence", "frame", "is_positive", "dice", "iou", "nsd"])
                w.writerows([m["sequence"], m["frame"], int(p), *map(float, x), float(n)]
                            for m, p, x, n in zip(test.meta, positive, d, nsd))


if __name__ == "__main__":
    main()
