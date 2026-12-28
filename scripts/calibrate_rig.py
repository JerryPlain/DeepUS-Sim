#!/usr/bin/env python
"""Find the rig: how the probe sits on the arm, where the phantom lies, and how late the pictures are.

    python scripts/calibrate_rig.py                                                # all sweeps; a few minutes on a GPU
    python scripts/calibrate_rig.py --hold-out scan2 scan5 scan6 scan11 scan14     # fit on the others, check on these

1. start    the mount length at which the probe faces touch the CBCT skin, the phantom where it was measured;
2. search   all 13 numbers at once, from every turn about the beam in 15-degree steps (``deepussim.calib.joint``);
3. refine   the best four turns, then the best one on every grid point;
4. check    the score of every sweep, also of those held out, and what one wrong number costs.

Writes ``<out>`` (JSON) and prints the constants for ``src/deepussim/calib/rig.py``.
"""
from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from _common import CBCT, DATA, FAN, sequence_paths, write_json
from deepussim.calib import T_WORLD_FROM_CBCT_MEASURED, UsFan
from deepussim.calib.joint import NAMES, SPREAD, JointCalibration, ee_from_probe, world_from_cbct
from deepussim.calib.skin import skin_depths
from deepussim.data import load_sequence, load_volume
from deepussim.geometry import invert, meters_to_mm


def faces(sweeps, p, measured, middle_m, every: int = 10) -> np.ndarray:
    """``T_cbct_from_probe`` (mm) of every ``every``-th contact frame for the numbers ``p``."""
    inv, mount = invert(world_from_cbct(p, measured, middle_m)), ee_from_probe(p)
    return np.stack([meters_to_mm(inv @ T @ mount) for s in sweeps for T in s.poses[s.contact][::every]])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sequences", nargs="+", type=Path, default=None)
    ap.add_argument("--hold-out", nargs="*", default=[], metavar="SCAN", help="sweeps that only check the result")
    ap.add_argument("--mount-mm", type=float, default=183.0, help="a first guess of the mount length")
    ap.add_argument("--volume", type=Path, default=CBCT)
    ap.add_argument("--fan", type=Path, default=FAN)
    ap.add_argument("--step-deg", type=float, default=15.0, help="step between the turns the search starts from")
    ap.add_argument("--population", type=int, default=192)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", type=Path, default=DATA / "calibration" / "rig.json")
    args = ap.parse_args()

    t0 = time.time()
    volume, fan, measured = load_volume(args.volume), UsFan.load(args.fan), T_WORLD_FROM_CBCT_MEASURED
    with ThreadPoolExecutor(8) as pool:                               # as recorded: the delay is one of the unknowns
        sweeps = list(pool.map(lambda p: load_sequence(p, delay_s=0.0), args.sequences or sequence_paths()))
    fit = [s for s in sweeps if s.name not in args.hold_out]
    problem = JointCalibration(volume, fit, fan, measured, device=args.device)

    # 1  the length at which the faces touch the skin
    start = np.zeros(len(NAMES))
    start[NAMES.index("z")] = args.mount_mm
    depth = skin_depths(volume, faces(fit, start, measured, problem.middle_m))
    start[NAMES.index("z")] = args.mount_mm - np.nanmedian(depth)
    print(f"with a mount of {args.mount_mm:.0f} mm the faces lie {np.nanmedian(depth):.0f} mm inside the body: "
          f"start at {start[NAMES.index('z')]:.0f} mm  ({time.time() - t0:.0f} s)", flush=True)

    # 2  every turn about the beam
    found = []
    for deg in np.arange(0.0, 360.0, args.step_deg):
        g = start.copy()
        g[NAMES.index("turn")] = deg
        found.append(problem.search(g, population=args.population, share=0.25))
        print(f"  started at {deg:5.0f} deg: score {found[-1][0]:.3f} at {found[-1][1][2] % 360:6.1f} deg", flush=True)
    found.sort(key=lambda b: -b[0])

    # 3  refine
    around = start.copy()
    spread = np.array(SPREAD)
    fine = [problem.search(b[1], spread * 0.35, 30, args.population, 0.25, around=around, seed=1) for b in found[:4]]
    best = max(fine, key=lambda b: b[0])[1]
    score, best = problem.search(best, spread * 0.12, 30, args.population // 2, around=around, seed=2)
    best[2] = (best[2] + 180.0) % 360.0 - 180.0
    print(f"best score {score:.3f}  ({time.time() - t0:.0f} s)")
    for name, value in zip(NAMES, best):
        print(f"  {name:11s} {value:8.3f}")

    # 4  check
    every = JointCalibration(volume, sweeps, fan, measured, device=args.device) if args.hold_out else problem
    each = every.per_sweep(best)[0].cpu().numpy()
    held = np.array([s in args.hold_out for s in every.names])
    print("per sweep:", "  ".join(f"{n}{'*' if h else ''} {v:.2f}" for n, v, h in zip(every.names, each, held)))
    if held.any():
        print(f"mean on the {(~held).sum()} sweeps of the fit {each[~held].mean():.3f}, on the {held.sum()} held out (*) "
              f"{each[held].mean():.3f}")
    wrong = {}
    for label, k, value in (("without the delay", "delay", 0.0), ("turned by 180 deg", "turn", best[2] + 180.0),
                            ("mount 10 mm longer", "z", best[5] + 10.0), ("phantom 10 mm to the side", "phantom_x", best[9] + 10.0)):
        g = best.copy()
        g[NAMES.index(k)] = value
        wrong[label] = float(every.score(g)[0])
        print(f"  {label:26s} {wrong[label]:.3f}")
    delays = np.arange(0.0, 1.001, 0.02)
    g = np.tile(best, (len(delays), 1))
    g[:, NAMES.index("delay")] = delays
    own = delays[every.per_sweep(g).cpu().numpy().argmax(0)]
    print("the delay every sweep would choose on its own (s):", " ".join(f"{d:.2f}" for d in own))
    depth = skin_depths(volume, faces(sweeps, best, measured, every.middle_m))
    q = np.nanpercentile(depth, [25, 50, 75])
    print(f"probe faces inside the skin: median {q[1]:.1f} mm (quartiles {q[0]:.1f} to {q[2]:.1f}); the images know nothing of it")

    E, W = ee_from_probe(best), world_from_cbct(best, measured, every.middle_m)
    write_json(args.out, {"score": score, "numbers": dict(zip(NAMES, best)), "hold_out": args.hold_out,
                          "per_sweep": dict(zip(every.names, each)), "one_wrong_number": wrong,
                          "delay_per_sweep": dict(zip(every.names, own)), "skin_depth_mm_quartiles": q,
                          "turns": [[round(v, 4), round(float(b[2] % 360), 1)] for v, b in found],
                          "phantom_middle_m": every.middle_m, "T_ee_from_probe": E, "T_world_from_cbct": W, "image_delay_s": best[12]})
    print(f"\nMOUNT = {np.round(best[:6], 2).tolist()}\nPHANTOM = {np.round(best[6:12], 2).tolist()}\n"
          f"PHANTOM_MIDDLE_M = {np.round(every.middle_m, 5).tolist()}\nIMAGE_DELAY_S = {best[12]:.3f}\n-> {args.out}  "
          f"({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
