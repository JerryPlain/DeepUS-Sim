"""Scale-up dataset records: one aligned (US image, pose, anatomy mask, contact force) tuple.

:class:`DatasetWriter` streams samples to ``<out>/sample_000000.npz`` plus an ``index.json``
manifest. It clears stale samples on open so a directory always reflects exactly one run.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class Sample:
    image: np.ndarray                 # (H, W) float in [0, 1]
    pose: np.ndarray                  # 4x4 T_cbct_from_probe (mm)
    mask: np.ndarray | None = None    # (H, W) int label map, same grid as the image
    force: np.ndarray | None = None   # contact force (N), sim only
    meta: dict = field(default_factory=dict)


def save_sample(path, s: Sample) -> None:
    arrays = {"image": np.asarray(s.image, np.float32), "pose": np.asarray(s.pose, np.float64),
              "meta_json": np.array(json.dumps(s.meta))}
    if s.mask is not None:
        arrays["mask"] = np.asarray(s.mask, np.int16)
    if s.force is not None:
        arrays["force"] = np.asarray(s.force, np.float32)
    np.savez_compressed(path, **arrays)


def load_sample(path) -> Sample:
    with np.load(path, allow_pickle=False) as z:
        return Sample(image=z["image"], pose=z["pose"],
                      mask=z["mask"] if "mask" in z else None,
                      force=z["force"] if "force" in z else None,
                      meta=json.loads(str(z["meta_json"])) if "meta_json" in z else {})


class DatasetWriter:
    def __init__(self, out_dir, meta: dict | None = None):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        for f in self.out_dir.glob("sample_*.npz"):
            f.unlink()
        (self.out_dir / "index.json").unlink(missing_ok=True)
        self.meta = meta or {}
        self.index: list[dict] = []

    def add(self, sample: Sample) -> Path:
        path = self.out_dir / f"sample_{len(self.index):06d}.npz"
        save_sample(path, sample)
        self.index.append({"file": path.name, **sample.meta})
        return path

    def close(self) -> None:
        manifest = {"count": len(self.index), "meta": self.meta, "samples": self.index}
        (self.out_dir / "index.json").write_text(json.dumps(manifest, indent=2))

    def __len__(self) -> int:
        return len(self.index)

    def __enter__(self) -> DatasetWriter:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
