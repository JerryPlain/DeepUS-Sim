#!/usr/bin/env python
"""Liver-segmentation datasets with automatic, US-aligned masks.

Real US (by-sequence train/test split, no frame leakage)::

    python scripts/build_liver_dataset.py real

  every frame of every sweep gets its LC2-refined pose (one rigid correction per sweep);
  near-duplicate frames are removed (keep a frame once the probe moved >= 6 mm or 15 deg);
  the CBCT liver label is projected onto the US grid and confidence-cropped (see
  ``deepussim.labels``).

Generated US (same rule, masks from the render poses)::

    python scripts/build_liver_dataset.py generated --rendered data/rendered/cut/rendered_us.npz --name gen_cut

  ``--reuse-masks data/liver_seg/gen_cut`` keeps the frames + masks of an existing set and only
  swaps the images -- a controlled comparison where two arms differ *only* in the renderer.

Layout: ``data/liver_seg/<split>/{images.npy, masks.npy, meta.csv}``.
"""
from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path

import numpy as np

from _common import FAN, LABELS, LC2_DIR, LIVER_SEG, SEQUENCES, lc2_path, sequence_paths, write_json
from deepussim.calib import UsFan
from deepussim.data import load_sequence, load_volume
from deepussim.labels import LIVER, MaskRule, clean_organ_mask
from deepussim.lc2 import load_registration, refined_sweep_poses
from deepussim.reslice import labels_on_us_grid
from deepussim.trajectory import greedy_keyframes

TEST_SEQUENCES = ("scan2", "scan5", "scan6", "scan11", "scan14")


def write_split(out: Path, images: list, masks: list, meta: list[dict]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "images.npy", np.stack(images).astype(np.uint8))
    np.save(out / "masks.npy", np.stack(masks).astype(np.uint8))
    with (out / "meta.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(meta[0]))
        w.writeheader()
        w.writerows(meta)
    npos = sum(m["is_positive"] for m in meta)
    print(f"{out.name}: {len(meta)} frames ({npos} positive / {len(meta) - npos} negative)")


def build_real(args, labels, fan, rule) -> None:
    split = {"train": ([], [], []), "test": ([], [], [])}
    for path in sequence_paths(args.sequences_dir):
        reg = lc2_path(args.lc2_dir, path.stem)
        if reg is None:
            continue
        seq = load_sequence(path)
        poses = refined_sweep_poses(seq, load_registration(reg)["correction"])
        imgs, masks, meta = split["test" if path.stem in TEST_SEQUENCES else "train"]
        n0 = len(meta)
        for j in greedy_keyframes(poses, args.dt_mm, args.dr_deg):
            organ = labels_on_us_grid(labels, poses[j], fan) == LIVER
            d = clean_organ_mask(seq.images[j], organ, rule)
            if d.mask is None:
                continue
            imgs.append(seq.images[j])
            masks.append(d.mask)
            meta.append({"sequence": path.name, "frame": int(j), "is_positive": int(d.decision == "positive"),
                         "organ_cov": round(d.organ_cov, 4), "conf_in_organ": round(d.conf_in_organ, 4),
                         "decision": d.decision})
        print(f"{path.name}: {len(meta) - n0} frames", flush=True)
    for name, (imgs, masks, meta) in split.items():
        write_split(args.out / name, imgs, masks, meta)
    write_json(args.out / "split.json", {"test_sequences": TEST_SEQUENCES, "rule": vars(rule),
                                         "dt_mm": args.dt_mm, "dr_deg": args.dr_deg})


def build_generated(args, labels, fan, rule) -> None:
    rd = np.load(args.rendered, allow_pickle=True)
    gen = np.clip(rd["generated_us"] * 255.0, 0, 255).astype(np.uint8)
    out = args.out / args.name
    if args.reuse_masks:                                  # controlled arm: same frames + masks
        meta = list(csv.DictReader((args.reuse_masks / "meta.csv").open()))
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / "images.npy", gen[[int(m["frame"]) for m in meta]])
        shutil.copy(args.reuse_masks / "masks.npy", out / "masks.npy")
        shutil.copy(args.reuse_masks / "meta.csv", out / "meta.csv")
        print(f"{out.name}: {len(meta)} frames, masks reused from {args.reuse_masks}")
        return
    imgs, masks, meta = [], [], []
    for i, pose in enumerate(rd["poses_cbct_mm"]):
        organ = labels_on_us_grid(labels, pose, fan) == LIVER
        d = clean_organ_mask(rd["generated_us"][i], organ, rule)
        if d.mask is None:
            continue
        imgs.append(gen[i])
        masks.append(d.mask)
        meta.append({"sequence": args.name, "frame": i, "is_positive": int(d.decision == "positive"),
                     "organ_cov": round(d.organ_cov, 4), "conf_in_organ": round(d.conf_in_organ, 4),
                     "decision": d.decision})
    write_split(out, imgs, masks, meta)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("real", "generated"))
    ap.add_argument("--rendered", type=Path, help="generated: rendered_us.npz")
    ap.add_argument("--name", default="gen", help="generated: output split name")
    ap.add_argument("--reuse-masks", type=Path, help="generated: copy frames + masks from this split")
    ap.add_argument("--sequences-dir", type=Path, default=SEQUENCES)
    ap.add_argument("--lc2-dir", type=Path, default=LC2_DIR)
    ap.add_argument("--labels", type=Path, default=LABELS)
    ap.add_argument("--fan", type=Path, default=FAN)
    ap.add_argument("--dt-mm", type=float, default=6.0)
    ap.add_argument("--dr-deg", type=float, default=15.0)
    ap.add_argument("--out", type=Path, default=LIVER_SEG)
    args = ap.parse_args()

    labels, fan, rule = load_volume(args.labels), UsFan.load(args.fan), MaskRule()
    if args.mode == "real":
        build_real(args, labels, fan, rule)
    else:
        if args.rendered is None:
            ap.error("generated mode needs --rendered")
        build_generated(args, labels, fan, rule)


if __name__ == "__main__":
    main()
