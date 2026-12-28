"""Shared defaults for the pipeline scripts (paths are relative to the repository root)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RUNS = ROOT / "runs"
FIGURES = ROOT / "figures"

CBCT = DATA / "cbct" / "CBCT.mhd"
LABELS = DATA / "cbct" / "liver.nrrd"              # scripts/outline_organ.py
COLORTABLE = DATA / "cbct" / "labels_colortable.csv"
SEQUENCES = DATA / "sequences"
PAIRS = DATA / "pairs"
TRAJECTORY = DATA / "trajectories" / "tilt.npz"
LIVER_SEG = DATA / "liver_seg"
FAN = ROOT / "configs" / "us_fan.json"

#: whole sweeps that no renderer and no segmentation head is trained on
TEST_SEQUENCES = ("scan2", "scan5", "scan6", "scan11", "scan14")


def sequence_paths(directory: Path = SEQUENCES) -> list[Path]:
    from deepussim.data import natural_key

    return sorted(Path(directory).glob("scan*.npz"), key=natural_key)


def recorded_frame(spec: str, sequences: Path = SEQUENCES) -> tuple[np.ndarray, np.ndarray]:
    """``<scan>:<frame of the recording>`` -> the real picture in [0, 1] and its ``T_cbct_from_probe`` (mm)."""
    from deepussim.calib import Rig
    from deepussim.data import load_sequence

    name, frame = spec.split(":")
    rig = Rig()
    seq = load_sequence(Path(sequences) / f"{name}.npz", rig.image_delay_s)
    at = int(np.flatnonzero(seq.recorded_index == int(frame))[0])
    return seq.images[at] / 255.0, rig.poses_cbct(seq.poses[at][None], name)[0]


def real_frames(n: int | None = None, held_out: bool = False, pairs: Path = PAIRS / "cbct") -> tuple[np.ndarray, np.ndarray]:
    """``n`` real frames (uint8), evenly spread over the training or the held-out sweeps, and their CBCT cuts."""
    sweep = np.load(Path(pairs) / "index.npz")["sweep"]
    at = np.flatnonzero(np.isin(sweep, TEST_SEQUENCES) == held_out)
    if n is not None and n < len(at):
        at = at[np.linspace(0, len(at) - 1, n).round().astype(int)]
    return tuple(np.stack([x[i] for i in at]) for x in (np.load(Path(pairs) / f, mmap_mode="r") for f in ("us.npy", "source.npy")))


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=_jsonable) + "\n", encoding="utf-8")


def _jsonable(x):
    if isinstance(x, (np.integer, np.floating)):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    return str(x)
