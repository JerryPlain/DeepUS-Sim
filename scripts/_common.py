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
LABELS = DATA / "cbct" / "labels.nrrd"
COLORTABLE = DATA / "cbct" / "labels_colortable.csv"
SEQUENCES = DATA / "sequences"
LC2_DIR = DATA / "lc2"
PAIRS = DATA / "pairs" / "pairs.npz"
TRAJECTORY = DATA / "trajectories" / "tilt.npz"
LIVER_SEG = DATA / "liver_seg"
FAN = ROOT / "configs" / "us_fan.json"


def sequence_paths(directory: Path = SEQUENCES) -> list[Path]:
    from deepussim.data import natural_key

    return sorted(Path(directory).glob("scan*.npz"), key=natural_key)


def lc2_path(lc2_dir: Path, seq_name: str) -> Path | None:
    """``<lc2_dir>/<scan>.npz`` (or the legacy ``<scan>_global.npz``)."""
    for name in (f"{seq_name}.npz", f"{seq_name}_global.npz"):
        if (Path(lc2_dir) / name).exists():
            return Path(lc2_dir) / name
    return None


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=_jsonable) + "\n", encoding="utf-8")


def _jsonable(x):
    if isinstance(x, (np.integer, np.floating)):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    return str(x)
