#!/usr/bin/env python
"""Measure how strongly tissue of a given CBCT grey value echoes, and what an air gap under the probe costs.

    python scripts/measure_echoes.py          # needs the pairs of scripts/build_pairs.py, about two minutes

Every pixel of a real picture has its CBCT grey value at the same place, so the relation can be read off the pairs. The ten
training sweeps give the numbers that are written into ``src/deepussim/render/physics.py``. As a check the fit is repeated on
two halves of them, and on the five sweeps that no renderer is trained on: a relation that belongs to the phantom has to come
out the same every time.

Writes ``data/calibration/echo.json``.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np

from _common import DATA, FAN, PAIRS, TEST_SEQUENCES, write_json
from deepussim.calib import UsFan
from deepussim.calib.echo import fit_echoes


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", type=Path, default=PAIRS / "cbct")
    ap.add_argument("--fan", type=Path, default=FAN)
    ap.add_argument("--per-sweep", type=int, default=40, help="pairs per sweep, evenly spread: every sweep counts the same")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--out", type=Path, default=DATA / "calibration" / "echo.json")
    args = ap.parse_args()

    fan = UsFan.load(args.fan)
    index = np.load(args.pairs / "index.npz")
    cuts, real = (np.load(args.pairs / f"{name}.npy", mmap_mode="r") for name in ("source", "us"))
    sweeps = index["sweep"]
    names = list(dict.fromkeys(sweeps.tolist()))
    training = [name for name in names if name not in TEST_SEQUENCES]
    sets = {"training sweeps": training, "one half": training[::2], "the other half": training[1::2],
            "held-out sweeps": list(TEST_SEQUENCES)}

    def spread(name):
        own = np.flatnonzero(sweeps == name)
        return own[np.linspace(0, len(own) - 1, min(args.per_sweep, len(own))).astype(int)]

    fits = {}
    for title, chosen in sets.items():
        idx = np.sort(np.concatenate([spread(name) for name in chosen]))
        fits[title] = fit_echoes(cuts[idx], real[idx], fan, jobs=args.jobs)
        print(f"{title}: {len(idx)} pairs, mean error {fits[title].error:.3f}", flush=True)

    def table(first, column, rows):
        print("\n" + f"{first:>17s}" + "".join(f"{v:7g}" for v in column))
        for title, values in rows.items():
            print(f"{title:>17s}" + "".join(f"{v:7.1f}" for v in values))

    some = next(iter(fits.values()))
    table("grey value", some.grey, {title: fit.echo_db for title, fit in fits.items()})
    table("air gap in mm", some.gap_mm, {title: fit.coupling_db for title, fit in fits.items()})
    print("\n(dB; the brightest tissue and a gap of 0 mm are 0)")
    for title, fit in fits.items():
        print(f"{title:>17s}: brightest tissue at the probe {fit.gain_db:.1f} dB below white, "
              f"{fit.fall_db_cm:.2f} dB darker per cm")
    write_json(args.out, {"pairs": args.pairs.name, "fits": {title: asdict(fit) for title, fit in fits.items()}})
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
