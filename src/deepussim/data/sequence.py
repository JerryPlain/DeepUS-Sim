"""A recorded robotic US sweep: B-mode frames + synchronised end-effector poses.

On disk a sequence is one ``.npz`` (written by ``scripts/extract_rosbags.py``)::

    images          (N, H, W) uint8   grayscale B-mode frames
    poses           (N, 4, 4) float   T_base_from_ee in metres (robot forward kinematics)
    contact         (N,)      bool    False for dark / lift-off frames (tagged, never dropped)
    stamps          (N,)      float   image header stamps (s)
    mean_intensity  (N,)      float   per-frame grey mean (the contact-tag statistic)
    sync_dt_s       (N,)      float   |image stamp - matched pose stamp|
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class Sequence:
    name: str
    images: np.ndarray
    poses: np.ndarray
    contact: np.ndarray
    extra: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.images)

    @property
    def contact_indices(self) -> np.ndarray:
        return np.flatnonzero(self.contact)

    def save(self, path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, images=self.images, poses=self.poses,
                            contact=self.contact, **self.extra)
        return path


def load_sequence(path) -> Sequence:
    path = Path(path)
    with np.load(path, allow_pickle=False) as z:
        extra = {k: z[k] for k in z.files if k not in ("images", "poses", "contact")}
        return Sequence(name=path.stem, images=z["images"], poses=np.asarray(z["poses"], float),
                        contact=np.asarray(z["contact"], bool), extra=extra)


def natural_key(path) -> tuple[int, str]:
    """Sort ``scan2`` before ``scan10`` (and ``scan3_global.npz`` by its scan number)."""
    stem = Path(path).stem
    m = re.search(r"(\d+)", stem)
    return (int(m.group(1)) if m else 10**9, stem)
