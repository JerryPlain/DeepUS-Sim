#!/usr/bin/env python
"""Build the {CBCT sector <-> real US} training pairs from the LC2-registered frames.

    python scripts/build_pairs.py                                   # CBCT source (CUT)
    python scripts/build_pairs.py --source physics \\
        --out data/pairs_physics/pairs.npz                             # physics source (refiner)

The CBCT is sampled directly onto the fitted US display grid at each LC2-refined pose, so it is
pixel-aligned with the real frame by construction. With ``--source physics`` the renderer input
becomes the physics B-mode render of that sector: a generator trained on those pairs only has to
add realistic texture to already-correct depth physics (the *physics-refined* renderer).

Keys: ``source`` (renderer input, [0, 1]), ``cbct`` (CBCT sector, [0, 1]), ``us`` (real frame,
0-255), ``refined_poses``, ``sequence``, ``frame_index``, ``lc2_before/after``,
``inside_before/after``, ``source_kind``.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from _common import CBCT, FAN, LC2_DIR, PAIRS, lc2_path, sequence_paths
from deepussim.calib import UsFan
from deepussim.data import load_sequence, load_volume
from deepussim.lc2 import load_registration
from deepussim.render.physics import render_display
from deepussim.reslice import cbct_on_us_grid


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sequences", nargs="+", type=Path, default=None)
    ap.add_argument("--lc2-dir", type=Path, default=LC2_DIR)
    ap.add_argument("--volume", type=Path, default=CBCT)
    ap.add_argument("--fan", type=Path, default=FAN)
    ap.add_argument("--source", choices=("cbct", "physics"), default="cbct")
    ap.add_argument("--depth-mm", type=float, default=93.0, help="physics source: depth over the image")
    ap.add_argument("--out", type=Path, default=PAIRS)
    args = ap.parse_args()

    volume, fan = load_volume(args.volume), UsFan.load(args.fan)
    cols = {k: [] for k in ("cbct", "us", "refined_poses", "sequence", "frame_index", "lc2_before",
                            "lc2_after", "inside_before", "inside_after")}
    for path in args.sequences or sequence_paths():
        reg_path = lc2_path(args.lc2_dir, path.stem)
        if reg_path is None:
            print(f"skip {path.name}: no LC2 result in {args.lc2_dir}")
            continue
        seq, reg = load_sequence(path), load_registration(reg_path)
        for k, (fr, pose) in enumerate(zip(reg["indices"], reg["refined_poses"])):
            cols["cbct"].append(cbct_on_us_grid(volume, pose, fan))
            cols["us"].append(seq.images[int(fr)].astype(np.float32))
            cols["refined_poses"].append(pose)
            cols["sequence"].append(path.name)
            cols["frame_index"].append(int(fr))
            for key in ("lc2_before", "lc2_after", "inside_before", "inside_after"):
                cols[key].append(float(reg[key][k]))
        print(f"{path.name}: {len(reg['indices'])} pairs")

    arrays = {k: np.asarray(v) for k, v in cols.items()}
    arrays["cbct"] = arrays["cbct"].astype(np.float32)
    if args.source == "physics":
        support = fan.support_mask()
        arrays["source"] = np.stack([render_display(c, args.depth_mm, support=support)
                                     for c in arrays["cbct"]]).astype(np.float32)
    else:
        arrays["source"] = arrays["cbct"]
    arrays["source_kind"] = np.array(args.source)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **arrays)
    with (args.out.parent / "manifest.csv").open("w", newline="") as fh:
        keys = ("sequence", "frame_index", "lc2_before", "lc2_after", "inside_before", "inside_after")
        w = csv.writer(fh)
        w.writerow(("pair_index",) + keys)
        for i in range(len(arrays["us"])):
            w.writerow([i] + [arrays[k][i] for k in keys])
    print(f"{len(arrays['us'])} pairs ({args.source} source), LC2 "
          f"{arrays['lc2_before'].mean():.3f} -> {arrays['lc2_after'].mean():.3f} -> {args.out}")


if __name__ == "__main__":
    main()
