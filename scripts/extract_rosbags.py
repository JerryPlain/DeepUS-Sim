#!/usr/bin/env python
"""Extract robotic US sweeps from ROS1 bags into pose-synced ``.npz`` sequences.

    python scripts/extract_rosbags.py data/rosbags/scan*.bag --out data/sequences

Each image is matched to the nearest end-effector pose by header stamp; dark (lift-off)
frames are tagged ``contact = False``. Needs ``pip install rosbags`` (no ROS install).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from _common import SEQUENCES
from deepussim.data.rosbag import extract_sequence


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bags", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=SEQUENCES)
    ap.add_argument("--dark-threshold", type=float, default=6.0, help="grey mean below = no contact")
    ap.add_argument("--max-sync-dt", type=float, default=None, help="drop images farther (s) from a pose")
    args = ap.parse_args()

    for bag in args.bags:
        seq = extract_sequence(bag, dark_threshold=args.dark_threshold, max_sync_dt_s=args.max_sync_dt)
        path = seq.save(args.out / f"{seq.name}.npz")
        dt = seq.extra["sync_dt_s"]
        print(f"{seq.name}: {len(seq)} frames, {int((~seq.contact).sum())} dark, "
              f"sync dt median {np.median(dt) * 1e3:.1f} ms -> {path}")


if __name__ == "__main__":
    main()
