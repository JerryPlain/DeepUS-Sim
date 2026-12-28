"""A recorded robotic US sweep: B-mode frames + synchronised end-effector poses.

On disk a sequence is one ``.npz`` (written by ``scripts/extract_rosbags.py``)::

    images          (N, H, W) uint8   grayscale B-mode frames
    poses           (N, 4, 4) float   T_base_from_ee in metres, at the image *stamps*
    contact         (N,)      bool    False for dark / lift-off frames (tagged, never dropped)
    stamps          (N,)      float   image header stamps (s): when the computer received the picture
    mean_intensity  (N,)      float   per-frame grey mean (the contact-tag statistic)
    sync_dt_s       (N,)      float   |image stamp - matched pose stamp|

**The pictures are late.** Beamforming, the scanner's video output and the frame grabber take time, so a picture
is stamped well after the probe took it. :func:`load_sequence` therefore gives every picture the pose that the arm
had ``IMAGE_DELAY_S`` earlier; the pictures of the first moments, whose pose nobody recorded, are left out.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..calib.rig import IMAGE_DELAY_S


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

    @property
    def recorded_index(self) -> np.ndarray:
        """Where every frame stands in the recording (the first frames may have been left out)."""
        return np.asarray(self.extra.get("recorded_index", np.arange(len(self))))

    def save(self, path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, images=self.images, poses=self.poses,
                            contact=self.contact, **self.extra)
        return path


def load_sequence(path, delay_s: float = IMAGE_DELAY_S) -> Sequence:
    """Load a sweep with the pose of every frame at the moment the probe took it.

    ``delay_s=0`` returns the file as recorded (poses at the image stamps).
    """
    path = Path(path)
    with np.load(path, allow_pickle=False) as z:
        extra = {k: z[k] for k in z.files if k not in ("images", "poses", "contact")}
        seq = Sequence(name=path.stem, images=z["images"], poses=np.asarray(z["poses"], float),
                       contact=np.asarray(z["contact"], bool), extra=extra)
    return at_capture_time(seq, delay_s) if delay_s and "stamps" in extra else seq


def at_capture_time(seq: Sequence, delay_s: float) -> Sequence:
    """The poses ``delay_s`` before the stamps, interpolated; frames without a known pose are dropped."""
    from scipy.spatial.transform import Rotation, Slerp

    stamps = np.asarray(seq.extra["stamps"], float)
    new = np.r_[True, np.diff(stamps) > 1e-6]                       # a repeated stamp carries no new pose
    t, poses = stamps[new], seq.poses[new]
    known = (stamps - delay_s >= t[0]) & (stamps - delay_s <= t[-1])
    taken = stamps[known] - delay_s
    out = np.tile(np.eye(4), (len(taken), 1, 1))
    out[:, :3, :3] = Slerp(t, Rotation.from_matrix(poses[:, :3, :3]))(taken).as_matrix()
    out[:, :3, 3] = np.stack([np.interp(taken, t, poses[:, i, 3]) for i in range(3)], 1)
    n = len(stamps)
    extra = {k: v[known] if np.ndim(v) and len(v) == n else v for k, v in seq.extra.items()}
    return Sequence(name=seq.name, images=seq.images[known], poses=out, contact=seq.contact[known],
                    extra={**extra, "recorded_index": np.flatnonzero(known)})


def natural_key(path) -> tuple[int, str]:
    """Sort ``scan2`` before ``scan10`` (and ``scan3_global.npz`` by its scan number)."""
    stem = Path(path).stem
    m = re.search(r"(\d+)", stem)
    return (int(m.group(1)) if m else 10**9, stem)
