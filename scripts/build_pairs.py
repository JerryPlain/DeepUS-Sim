#!/usr/bin/env python
"""Build the {CBCT cut <-> real US} training pairs: the pictures taken in contact, next to the cut that each one shows.

    python scripts/build_pairs.py                                      # CBCT source (CUT)        -> data/pairs/cbct
    python scripts/build_pairs.py --source physics                     # physics source (refiner) -> data/pairs/physics
    python scripts/build_pairs.py --rig configs/rig_superseded.json \\
        --frames-of data/pairs/cbct --out data/pairs/superseded           # the same pictures, another geometry

The CBCT is sampled straight onto the US display grid at the calibrated pose, so a pair is pixel-aligned by
construction. With ``--source physics`` the renderer input is the physics B-mode of that cut instead: a generator
trained on those pairs only has to add realistic texture (the *physics-refined* renderer).

Layout of the folder::

    source.npy   (N, H, W) uint8   renderer input
    us.npy       (N, H, W) uint8   the real frame, black outside the fan
    index.npz    sweep, frame (in the recording), poses (T_cbct_from_probe, mm), inside, source_kind
"""
from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from _common import CBCT, FAN, PAIRS, sequence_paths
from deepussim.calib import Rig, UsFan
from deepussim.data import load_sequence, load_volume
from deepussim.render.physics import render_display
from deepussim.reslice import grey, render_on_us_grid


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sequences", nargs="+", type=Path, default=None)
    ap.add_argument("--volume", type=Path, default=CBCT)
    ap.add_argument("--fan", type=Path, default=FAN)
    ap.add_argument("--rig", type=Path, default=None, help="rig.json of calibrate_rig.py (default: calib/rig.py)")
    ap.add_argument("--source", choices=("cbct", "physics"), default="cbct")
    ap.add_argument("--every", type=int, default=2, help="use every n-th contact frame")
    ap.add_argument("--min-inside", type=float, default=0.85, help="smallest share of the fan inside the CBCT")
    ap.add_argument("--frames-of", type=Path, help="take exactly the frames of this set of pairs")
    ap.add_argument("--jobs", type=int, default=min(16, os.cpu_count() or 1))
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    out = args.out or PAIRS / args.source

    volume, fan, rig = load_volume(args.volume), UsFan.load(args.fan), Rig.load(args.rig)
    support, t0 = fan.support_mask(), time.time()
    like = np.load(args.frames_of / "index.npz") if args.frames_of else None

    def cut(pose):
        img, valid = render_on_us_grid(volume, pose, fan)
        sector = grey(img, volume.window) * valid
        if args.source == "physics":
            sector = render_display(sector, fan)
        return np.round(sector * 255).astype(np.uint8), valid.sum() / support.sum()

    source, real, index = [], [], {"sweep": [], "frame": [], "poses": [], "inside": []}
    for path in args.sequences or sequence_paths():
        seq = load_sequence(path, rig.image_delay_s)
        recorded = seq.recorded_index
        if like is not None:
            idx = np.flatnonzero(np.isin(recorded, like["frame"][like["sweep"] == path.stem]))
        else:
            idx = seq.contact_indices[:: args.every]
        poses = rig.poses_cbct(seq.poses[idx], seq.name)
        with ThreadPoolExecutor(args.jobs) as pool:
            cuts = list(pool.map(cut, poses))
        keep = [k for k, (_, inside) in enumerate(cuts) if like is not None or inside >= args.min_inside]
        for k in keep:
            source.append(cuts[k][0])
            real.append(np.where(support, seq.images[idx[k]], 0).astype(np.uint8))
            for key, value in (("sweep", path.stem), ("frame", int(recorded[idx[k]])), ("poses", poses[k]),
                               ("inside", cuts[k][1])):
                index[key].append(value)
        print(f"{path.stem:7s} {len(seq.contact_indices):5d} frames in contact, {len(keep):4d} pairs"
              f"  ({time.time() - t0:.0f} s)", flush=True)

    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "source.npy", np.stack(source))
    np.save(out / "us.npy", np.stack(real))
    np.savez(out / "index.npz", source_kind=args.source, **{k: np.asarray(v) for k, v in index.items()})
    print(f"{len(source)} pairs ({args.source} source) -> {out}")


if __name__ == "__main__":
    main()
