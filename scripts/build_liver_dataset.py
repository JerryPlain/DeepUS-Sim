#!/usr/bin/env python
"""Liver-segmentation datasets with automatic, US-aligned masks.

Real US (by-sequence train/test split, no frame leakage)::

    python scripts/build_liver_dataset.py real

  takes the frames recorded in contact, at their calibrated poses; near-duplicates are removed
  (keep a frame once the probe moved >= 6 mm or 15 deg); the CBCT liver label (outlined with
  ``scripts/outline_organ.py``) is projected onto the US grid and confidence-cropped (see
  ``deepussim.labels``). ``<split>/look.jpg`` shows the result: look at it.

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
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from _common import FAN, LABELS, LIVER_SEG, SEQUENCES, TEST_SEQUENCES, sequence_paths, write_json
from deepussim.calib import Rig, UsFan
from deepussim.data import load_sequence, load_volume
from deepussim.labels import LIVER, MaskRule, clean_organ_mask
from deepussim.reslice import labels_on_us_grid
from deepussim.trajectory import greedy_keyframes
from deepussim.viz.display import crop_box, stretch


def look(path: Path, images: list, masks: list, meta: list[dict], support: np.ndarray, n: int = 40) -> None:
    """A contact sheet: evenly chosen frames, the mask as an outline (nothing drawn: no liver in this frame)."""
    from PIL import Image, ImageDraw
    from scipy.ndimage import binary_dilation

    box, w, h = crop_box(support), 270, 232
    pick = np.linspace(0, len(images) - 1, min(n, len(images))).round().astype(int)
    page = Image.new("RGB", (8 * w, -(-len(pick) // 8) * (h + 14)))
    draw = ImageDraw.Draw(page)
    for k, i in enumerate(pick):
        rgb = np.repeat((stretch(images[i] / 255.0, support) * 255).astype(np.uint8)[..., None], 3, axis=2)
        m = np.asarray(masks[i], bool)
        rgb[binary_dilation(m, iterations=3) & ~m] = (0x66, 0xCC, 0xEE)
        x, y = k % 8 * w, k // 8 * (h + 14)
        page.paste(Image.fromarray(rgb[box]).resize((w - 4, h - 4), Image.LANCZOS), (x, y + 14))
        draw.text((x + 2, y + 1), f"{Path(meta[i]['sequence']).stem} {meta[i]['frame']}", fill=(200, 200, 200))
    page.save(path, quality=88)


def write_split(out: Path, images: list, masks: list, meta: list[dict]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "images.npy", np.stack(images).astype(np.uint8))
    np.save(out / "masks.npy", np.stack(masks).astype(np.uint8))
    with (out / "meta.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(meta[0]))
        w.writeheader()
        w.writerows(meta)
    look(out / "look.jpg", images, masks, meta, UsFan.load(FAN).support_mask())
    npos = sum(m["is_positive"] for m in meta)
    print(f"{out.name}: {len(meta)} frames ({npos} positive / {len(meta) - npos} negative)")


def build_real(args, labels, fan, rule) -> None:
    rig, split = Rig(), {"train": ([], [], []), "test": ([], [], [])}
    for path in sequence_paths(args.sequences_dir):
        seq = load_sequence(path, rig.image_delay_s)
        idx = seq.contact_indices
        poses = rig.poses_cbct(seq.poses[idx], path.stem)
        keep = greedy_keyframes(poses, args.dt_mm, args.dr_deg)

        def decide(k, seq=seq, idx=idx, poses=poses):
            return clean_organ_mask(seq.images[idx[k]], labels_on_us_grid(labels, poses[k], fan) == LIVER, rule)

        with ThreadPoolExecutor(args.jobs) as pool:
            decided = list(pool.map(decide, keep))
        imgs, masks, meta = split["test" if path.stem in TEST_SEQUENCES else "train"]
        gated = 0
        for k, d in zip(keep, decided):
            if d.mask is None:
                gated += 1
                continue
            imgs.append(seq.images[idx[k]])
            masks.append(d.mask)
            meta.append({"sequence": path.name, "frame": int(seq.recorded_index[idx[k]]),
                         "is_positive": int(d.decision == "positive"), "organ_cov": round(d.organ_cov, 4),
                         "conf_in_organ": round(d.conf_in_organ, 4), "decision": d.decision})
        print(f"{path.name}: {len(keep) - gated} frames, {gated} left out (liver in the shadow)", flush=True)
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
    us, poses = rd["generated_us"], rd["poses_cbct_mm"]
    with ThreadPoolExecutor(args.jobs) as pool:
        decided = list(pool.map(lambda i: clean_organ_mask(us[i], labels_on_us_grid(labels, poses[i], fan) == LIVER, rule),
                                range(len(poses))))
    imgs, masks, meta = [], [], []
    for i, d in enumerate(decided):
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
    ap.add_argument("--labels", type=Path, default=LABELS)
    ap.add_argument("--fan", type=Path, default=FAN)
    ap.add_argument("--dt-mm", type=float, default=6.0)
    ap.add_argument("--dr-deg", type=float, default=15.0)
    ap.add_argument("--jobs", type=int, default=8)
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
