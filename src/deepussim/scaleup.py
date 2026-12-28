"""Scale-up: write aligned (US image, pose, anatomy mask, contact force) samples at scale.

For every candidate probe pose (``T_cbct_from_probe``, mm):

1. *(optional, sim)* drive the FR3 to the pose in the Genesis world, servo to a target force,
   and keep the **achieved** pose + contact force. A pose is written only if the probe made
   contact **and** reached its target -- contact alone is a false positive (an arm link can graze
   the phantom while IK stalls far away);
2. sample the CBCT on the US display grid -> renderer input; drop poses that image (almost) no
   tissue;
3. render the US appearance (physics / CUT / physics-refined -- any ``image -> image`` callable);
4. sample the label volume at the same pose -> the anatomy mask for free.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from .calib.fan import UsFan
from .calib.rig import T_WORLD_FROM_CBCT
from .data.record import DatasetWriter, Sample
from .data.volume import Volume
from .geometry import invert, meters_to_mm, mm_to_meters
from .reslice import cbct_on_us_grid, labels_on_us_grid


def tissue_coverage(sector: np.ndarray, support: np.ndarray) -> float:
    """Share of fan pixels showing tissue (above 5 % of the sector's dynamic range)."""
    v = np.asarray(sector, float)[support]
    lo, hi = float(v.min()), float(v.max())
    return 0.0 if hi - lo < 1e-6 else float(np.mean(v > lo + 0.05 * (hi - lo)))


def pose_convergence(T_target: np.ndarray, T_achieved: np.ndarray) -> tuple[float, float, float]:
    """``(lateral_mm, |axial|_mm, rot_deg)`` miss of an achieved pose (m) w.r.t. its target.

    The servo moves the probe along the target's axis on purpose, so that part may be larger: a rigid
    face, 60 mm wide and tilted by 20 degrees, stands on its edge with its middle 10 mm above the skin.
    """
    T_target, T_achieved = np.asarray(T_target, float), np.asarray(T_achieved, float)
    axial = T_target[:3, 2] / (np.linalg.norm(T_target[:3, 2]) + 1e-12)
    d = T_achieved[:3, 3] - T_target[:3, 3]
    d_ax = float(d @ axial)
    lateral = float(np.linalg.norm(d - d_ax * axial))
    c = (np.trace(T_target[:3, :3].T @ T_achieved[:3, :3]) - 1.0) / 2.0
    return lateral * 1e3, abs(d_ax) * 1e3, float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def generate_dataset(out_dir, volume: Volume, poses_cbct_mm: Sequence[np.ndarray], fan: UsFan,
                     renderer: Callable[[np.ndarray], np.ndarray],
                     labels: Volume | None = None, scene=None,
                     T_world_from_cbct: np.ndarray = T_WORLD_FROM_CBCT,
                     force_target_n: float = 5.0, reach_lateral_mm: float = 8.0,
                     reach_axial_mm: float = 15.0, reach_rot_deg: float = 10.0,
                     min_coverage: float = 0.05, meta: dict | None = None) -> dict:
    """Write one :class:`Sample` per accepted pose. Returns the counts per outcome."""
    from tqdm import tqdm

    support = fan.support_mask()
    counts = {"written": 0, "no_contact": 0, "not_reached": 0, "empty": 0}
    with DatasetWriter(out_dir, meta={"fan": fan.__dict__, **(meta or {})}) as writer:
        for idx, T_nominal in enumerate(tqdm(poses_cbct_mm, desc="scale-up")):
            pose, force, info = np.asarray(T_nominal, float), None, {"index": idx}
            if scene is not None:
                target_world = T_world_from_cbct @ mm_to_meters(pose)
                scene.servo_to_force(target_world, target_n=force_target_n)
                if not scene.in_contact():
                    counts["no_contact"] += 1
                    continue
                achieved = scene.probe_pose()
                lat, ax, rot = pose_convergence(target_world, achieved)
                info["reach"] = {"lateral_mm": lat, "axial_mm": ax, "rot_deg": rot}
                if lat > reach_lateral_mm or ax > reach_axial_mm or rot > reach_rot_deg:
                    counts["not_reached"] += 1
                    continue
                force = scene.contact_force()
                pose = meters_to_mm(invert(T_world_from_cbct) @ achieved)
                info["pose_world_m"] = achieved.tolist()

            sector = cbct_on_us_grid(volume, pose, fan)
            if tissue_coverage(sector, support) < min_coverage:
                counts["empty"] += 1
                continue
            image = np.asarray(renderer(sector), np.float32) * support
            mask = labels_on_us_grid(labels, pose, fan) if labels is not None else None
            writer.add(Sample(image=image, pose=pose, mask=mask, force=force, meta=info))
            counts["written"] += 1
    return counts
