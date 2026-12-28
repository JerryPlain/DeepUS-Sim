#!/usr/bin/env python
"""Fit the probe's display fan once and freeze it to ``configs/us_fan.json``.

    python scripts/fit_us_fan.py --sequence data/sequences/scan1.npz

The fan is a property of the probe + depth setting, not of a sweep: fit it from one clean
sweep's contact-frame envelope and reuse it everywhere. Also reports the IoU between the fitted
sector and the thresholded envelope (a sanity check; speckle and the overlay keep it below 1).
"""
from __future__ import annotations

import argparse
from pathlib import Path

from _common import FAN, SEQUENCES
from deepussim.calib import US_SPACING_MM, UsFan, contact_envelope
from deepussim.calib.fan import fan_mask
from deepussim.data import load_sequence


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sequence", type=Path, default=SEQUENCES / "scan1.npz")
    ap.add_argument("--us-spacing", type=float, default=US_SPACING_MM, help="mm per display pixel")
    ap.add_argument("--out", type=Path, default=FAN)
    args = ap.parse_args()

    seq = load_sequence(args.sequence, delay_s=0.0)                  # only the pictures matter here
    fan = UsFan.fit(seq.images, seq.contact, args.us_spacing,
                    source=f"{args.sequence.name}//contact_envelope")
    env_mask = fan_mask(contact_envelope(seq.images, seq.contact))
    sup = fan.support_mask()
    iou = (sup & env_mask).sum() / (sup | env_mask).sum()

    print(f"apex (px)     : ({fan.apex_x_px:.1f}, {fan.apex_y_px:.1f})")
    print(f"r0 / r1 (px)  : {fan.r0_px:.1f} / {fan.r1_px:.1f}   fov {fan.fov_deg:.2f} deg")
    print(f"radius / depth: {fan.radius_mm:.2f} / {fan.depth_mm:.2f} mm   resid {fan.resid_px:.2f} px")
    print(f"support IoU vs envelope: {iou:.3f}")
    print(f"wrote {fan.save(args.out)}")


if __name__ == "__main__":
    main()
