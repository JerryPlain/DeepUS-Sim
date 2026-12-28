#!/usr/bin/env python
"""Novel probe trajectories by tilting/fanning the probe on the real scan lines.

    python scripts/generate_trajectories.py --out data/trajectories/tilt.npz

Each training sweep (the test sweeps stay out) is resampled to ``--per-line`` calibrated poses and
rocked by every (lateral, elevation) tilt; poses whose fan leaves the volume (coverage <
``--min-inside``) are clipped, and the ``--n-trajectories`` most orientation-novel sweeps are kept.
Content novelty (1 - NCC to the nearest real pose's CBCT fan) is reported as a check.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from _common import CBCT, FAN, TEST_SEQUENCES, TRAJECTORY, sequence_paths, write_json
from deepussim.calib import Rig, UsFan
from deepussim.data import load_sequence, load_volume
from deepussim.reslice import fraction_inside, reslice_polar
from deepussim.trajectory import TiltConfig, generate_tilt_trajectories, masked_ncc


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hold-out", nargs="*", default=list(TEST_SEQUENCES), metavar="SCAN")
    ap.add_argument("--volume", type=Path, default=CBCT)
    ap.add_argument("--fan", type=Path, default=FAN)
    ap.add_argument("--out", type=Path, default=TRAJECTORY)
    ap.add_argument("--lat-tilts-deg", nargs="+", type=float, default=[-24, -16, -8, 8, 16, 24])
    ap.add_argument("--elev-tilts-deg", nargs="+", type=float, default=[-12, 0, 12])
    ap.add_argument("--per-line", type=int, default=16)
    ap.add_argument("--n-trajectories", type=int, default=16)
    ap.add_argument("--radius-mm", type=float, default=8.0)
    ap.add_argument("--min-inside", type=float, default=0.9)
    ap.add_argument("--min-valid-fraction", type=float, default=0.8)
    ap.add_argument("--no-content-novelty", action="store_true")
    args = ap.parse_args()

    volume = load_volume(args.volume)
    geom = UsFan.load(args.fan).to_probe_geometry()
    rig, lines = Rig(), {}
    for path in sequence_paths():
        if path.stem not in args.hold_out:
            seq = load_sequence(path, rig.image_delay_s)
            lines[path.stem] = rig.poses_cbct(seq.poses, seq.name)[seq.contact_indices]

    def polar(pose):
        return reslice_polar(volume, pose, geom)

    cfg = TiltConfig(tuple(args.lat_tilts_deg), tuple(args.elev_tilts_deg), args.per_line,
                     args.n_trajectories, args.radius_mm, args.min_inside, args.min_valid_fraction)
    res = generate_tilt_trajectories(
        lines, coverage_fn=lambda p: fraction_inside(polar(p)), cfg=cfg,
        content_fn=None if args.no_content_novelty else (lambda p, r: 1.0 - masked_ncc(polar(p), polar(r))))

    sweeps = res.pop("sweeps")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **res)
    with args.out.with_name(args.out.stem + "_sweeps.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(sweeps[0]))
        w.writeheader()
        w.writerows(sweeps)
    info = {"n_candidates": sum(s["n_poses"] for s in sweeps), "n_inside": sum(s["n_valid"] for s in sweeps),
            "n_poses": len(res["poses_cbct_mm"]), "n_sweeps": len(res["selected_candidate_ids"]),
            "mean_beam_novelty_deg": float(res["beam_novelty_deg"].mean()),
            "mean_content_novelty": float(np.nanmean(res["content_novelty"])),
            "min_inside": float(res["inside_ratio"].min()),
            "real_beam_offset_deg_p95": float(np.percentile(res["real_beam_offset_deg"], 95)),
            "config": vars(cfg)}
    write_json(args.out.with_name(args.out.stem + "_info.json"), info)
    print(info)


if __name__ == "__main__":
    main()
