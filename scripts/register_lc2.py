#!/usr/bin/env python
"""LC2-refine the calibrated probe poses of every sweep against the CBCT.

    python scripts/register_lc2.py                       # all sweeps, global correction
    python scripts/register_lc2.py --sequences data/sequences/scan5.npz --method both

For each sweep, ``--n`` evenly spaced contact frames are unwrapped onto the polar fan; the
calibrated init poses come from the rig chain. ``global`` (recommended) searches ONE rigid
correction for the whole sweep; ``per-frame`` one per frame (diagnostic). Coverage of the fan
inside the volume is reported next to LC2: LC2 up while coverage drops is metric gaming.
Writes ``data/lc2/<scan>.npz`` (keys: indices, params, correction, refined_poses, lc2_before,
lc2_after, inside_before, inside_after).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from _common import CBCT, FAN, LC2_DIR, sequence_paths
from deepussim.calib import UsFan
from deepussim.data import load_sequence, load_volume
from deepussim.lc2 import build_problem, register_global, register_per_frame


def _report(tag: str, r: dict) -> None:
    b, a = np.asarray(r["lc2_before"]), np.asarray(r["lc2_after"])
    ib, ia = 100 * np.asarray(r["inside_before"]), 100 * np.asarray(r["inside_after"])
    print(f"  [{tag}] LC2 {b.mean():.3f} -> {a.mean():.3f} (improved {(a > b).sum()}/{len(a)})"
          f"   coverage {ib.mean():.0f}% -> {ia.mean():.0f}%")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sequences", nargs="+", type=Path, default=None)
    ap.add_argument("--volume", type=Path, default=CBCT)
    ap.add_argument("--fan", type=Path, default=FAN)
    ap.add_argument("--method", choices=("global", "per-frame", "both"), default="global")
    ap.add_argument("--n", type=int, default=10, help="contact frames per sweep")
    ap.add_argument("--max-trans-mm", type=float, default=15.0)
    ap.add_argument("--max-rot-deg", type=float, default=15.0)
    ap.add_argument("--out", type=Path, default=LC2_DIR)
    args = ap.parse_args()

    volume = load_volume(args.volume)
    fan = UsFan.load(args.fan)
    for path in args.sequences or sequence_paths():
        seq = load_sequence(path)
        problem = build_problem(volume, seq, fan, n_frames=args.n)
        print(f"{seq.name}: {len(problem.frames)} frames")
        out = {}
        if args.method in ("global", "both"):
            g = register_global(problem, args.max_trans_mm, args.max_rot_deg)
            _report("global", g)
            print(f"  correction rot {np.round(g['params'][:3], 2)} deg, "
                  f"trans {np.round(g['params'][3:], 1)} mm")
            out.update(g)
        if args.method in ("per-frame", "both"):
            p = register_per_frame(problem, args.max_trans_mm, args.max_rot_deg)
            _report("per-frame", p)
            out.update({f"perframe_{k}": v for k, v in p.items()})
        args.out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.out / f"{seq.name}.npz", **out)


if __name__ == "__main__":
    main()
