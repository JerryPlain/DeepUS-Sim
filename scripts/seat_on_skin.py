#!/usr/bin/env python
"""Measure the skin seat: how far the measured placement puts the probe faces inside the body.

    python scripts/seat_on_skin.py

In every in-contact frame the real transducer touches the skin, so after mapping through the
placement the probe faces must lie on the CBCT body surface. For each contact frame the skin is
found along the beam (air/tissue threshold), and the median depth along the mean beam gives the
translation ``SKIN_SEAT_MM`` that belongs in ``src/deepussim/calib/rig.py``.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from _common import CBCT, sequence_paths
from deepussim.calib import T_WORLD_FROM_CBCT, T_WORLD_FROM_CBCT_MEASURED, sequence_probe_poses_cbct
from deepussim.calib.seat import seat_offset_mm, skin_depths
from deepussim.data import load_sequence, load_volume


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--volume", type=Path, default=CBCT)
    ap.add_argument("--every", type=int, default=10, help="use every n-th contact frame")
    ap.add_argument("--press-mm", type=float, default=0.0, help="probe indentation to keep")
    args = ap.parse_args()

    volume = load_volume(args.volume)
    ee = np.concatenate([s.poses[s.contact][:: args.every] for s in map(load_sequence, sequence_paths())])
    raw = sequence_probe_poses_cbct(ee, T_WORLD_FROM_CBCT_MEASURED)
    d = skin_depths(volume, raw)
    off = seat_offset_mm(volume, raw, args.press_mm)
    now = skin_depths(volume, sequence_probe_poses_cbct(ee, T_WORLD_FROM_CBCT))
    print(f"{len(ee)} contact frames")
    print(f"measured placement : faces {np.nanmedian(d):.1f} mm inside the skin "
          f"(IQR {np.nanpercentile(d, 25):.1f}..{np.nanpercentile(d, 75):.1f})")
    print(f"current calibration: faces {np.nanmedian(now):.1f} mm inside the skin")
    print(f"SKIN_SEAT_MM = np.array([{off[0]:.4f}, {off[1]:.4f}, {off[2]:.4f}])")


if __name__ == "__main__":
    main()
