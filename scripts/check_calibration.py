#!/usr/bin/env python
"""Does the calibration fit? Three checks of different kinds, on every sweep, in about a minute.

    python scripts/check_calibration.py                                        # the rig of deepussim.calib.rig
    python scripts/check_calibration.py --rig "new=data/calibration/rig.json"  # and one more to compare with

* **structure**  what the calibration maximises: is the ultrasound dark where the CBCT stands out from its
  surroundings (vessels, gallbladder, stomach)? A turned or shifted picture scores near 0.1 or below.
* **LC2**        a similarity that the calibration never saw (Wein et al.; ``deepussim.lc2``).
* **skin**       no picture at all: the probe touched the phantom in every one of these frames, so its face has to lie
  on the skin of the CBCT, a few millimetres deeper where it was pressed in.

For comparison it also checks the rig as measured by hand and the one this repository used until December 2026
(``configs/rig_superseded.json``: the length of the hand counted twice, the picture turned, no image delay).
"""
from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from _common import CBCT, FAN, FIGURES, ROOT, sequence_paths, write_json
from deepussim.calib import T_WORLD_FROM_CBCT_MEASURED, Rig, UsFan, unwrap_fan
from deepussim.calib.skin import skin_depths
from deepussim.data import load_sequence, load_volume
from deepussim.geometry import make_transform, rot_z
from deepussim.lc2 import lc2_similarity
from deepussim.reslice import reslice_polar

SHAPE = (256, 128)                       # samples along the beam x scan lines


def poses(path: Path, rig: Rig, recorded: np.ndarray) -> np.ndarray:
    """``T_cbct_from_probe`` (mm) of the given frames of a recording, as ``rig`` sees them."""
    seq = load_sequence(path, rig.image_delay_s)
    at = np.searchsorted(seq.recorded_index, recorded)
    return rig.poses_cbct(seq.poses[at], path.stem)


def one_sweep(path: Path, rigs: dict[str, Rig], volume_path: Path, frames: int) -> dict:
    """LC2 and the depth of the probe face for every rig on one sweep, on the same frames."""
    fan, volume, late = UsFan.load(FAN), load_volume(volume_path), max(r.image_delay_s for r in rigs.values())
    geom = fan.to_probe_geometry(*SHAPE)
    seq = load_sequence(path, late)                                             # the first pictures have no pose
    idx = np.flatnonzero(seq.contact)
    idx = idx[np.linspace(0, len(idx) - 1, min(frames, len(idx))).round().astype(int)]
    us, recorded = [unwrap_fan(seq.images[i], fan, *SHAPE) for i in idx], seq.recorded_index[idx]
    out = {}
    for name, rig in rigs.items():
        P = poses(path, rig, recorded)
        out[name] = {"lc2": float(np.mean([lc2_similarity(u, reslice_polar(volume, p, geom)) for u, p in zip(us, P)])),
                     "depth_mm": skin_depths(volume, P)}
    return out


def structure(rigs: dict[str, Rig], volume_path: Path) -> dict[str, dict[str, float]]:
    """The score of the joint calibration (:mod:`deepussim.calib.joint`) for every rig and sweep."""
    from concurrent.futures import ThreadPoolExecutor

    from deepussim.calib.joint import JointCalibration, numbers_from

    with ThreadPoolExecutor(8) as pool:
        sweeps = list(pool.map(lambda p: load_sequence(p, delay_s=0.0), sequence_paths()))
    problem = JointCalibration(load_volume(volume_path), sweeps, UsFan.load(FAN), T_WORLD_FROM_CBCT_MEASURED)
    out = {}
    for name, rig in rigs.items():
        guesses = []
        for sweep in problem.names:                       # a correction of one sweep moves the phantom in that sweep
            C = rig.corrections.get(sweep, np.eye(4)).copy()
            C[:3, 3] /= 1000.0
            guesses.append(numbers_from(rig.T_ee_from_probe, rig.T_world_from_cbct @ np.linalg.inv(C),
                                        rig.image_delay_s, problem.measured, problem.middle_m))
        out[name] = dict(zip(problem.names, np.diag(problem.per_sweep(np.array(guesses)).cpu().numpy()).tolist()))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rig", action="append", default=[], metavar="NAME=rig.json", help="written by calibrate_rig.py")
    ap.add_argument("--volume", type=Path, default=CBCT)
    ap.add_argument("--frames", type=int, default=20, help="contact frames per sweep")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--out", type=Path, default=FIGURES / "calibration_check.json")
    args = ap.parse_args()

    t0 = time.time()
    rigs = {"as measured": Rig(make_transform(rot_z(-np.pi / 4), [0, 0, 0.183]), T_WORLD_FROM_CBCT_MEASURED, 0.0),
            "until December 2026": Rig.load(ROOT / "configs" / "rig_superseded.json"), "calibrated": Rig()}
    rigs.update({k: Rig.load(v) for k, v in (spec.split("=", 1) for spec in args.rig)})

    names = [p.stem for p in sequence_paths()]
    with ProcessPoolExecutor(args.jobs) as pool:
        jobs = [pool.submit(one_sweep, p, rigs, args.volume, args.frames) for p in sequence_paths()]
        score = structure(rigs, args.volume)
        sweeps = dict(zip(names, (j.result() for j in jobs)))

    result = {}
    print(f"{'':22s}{'structure':>10s}{'LC2':>8s}   probe faces under the skin (median, middle half)")
    for name in rigs:
        depth = np.concatenate([sweeps[s][name]["depth_mm"] for s in names])
        q = np.nanpercentile(depth, [25, 50, 75])
        result[name] = {"structure": score[name], "lc2": {s: sweeps[s][name]["lc2"] for s in names},
                        "face_depth_mm_quartiles": q, "n_frames": len(depth)}
        print(f"{name:22s}{np.mean(list(score[name].values())):10.3f}{np.mean(list(result[name]['lc2'].values())):8.3f}"
              f"   {q[1]:.1f} mm ({q[0]:.1f} to {q[2]:.1f})")
    print("\nsweep     " + "".join(f"{n[:21]:>24s}" for n in rigs) + "      (structure, LC2)")
    for s in names:
        print(f"{s:10s}" + "".join(f"{score[n][s]:17.3f}{sweeps[s][n]['lc2']:7.3f}" for n in rigs))
    write_json(args.out, result)
    print(f"-> {args.out}  ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
