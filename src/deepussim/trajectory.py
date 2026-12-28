"""Probe trajectories: novel views by *tilting* the probe on real scan lines.

Why tilt, not translation
-------------------------
The CBCT covers a small volume and the real sweeps already visited most of its reachable
surface, so any translation large enough to be novel pushes the fan out of the volume.
Orientation is the axis with headroom: rocking/fanning the probe at a real contact point makes
the beam cut new anatomy while

* staying inside the volume     -- the position barely moves (renderable);
* staying in-distribution       -- the orientation is a *real* pose +- a bounded tilt, never one
                                   that was computed from the surface of the body: a person who
                                   scans tilts the probe as the anatomy asks for;
* staying executable            -- each (line, tilt) pair is a continuous fanned sweep.

Novelty is therefore measured in orientation (beam angle to the nearest real poses) and in
content (1 - NCC between the CBCT fans), never by probe position alone.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from .geometry import rot_x, rot_y, rotation_angle_deg


def resample_poses(poses: np.ndarray, n: int) -> np.ndarray:
    """Resample a pose stack to ``n`` poses (lerp positions, slerp rotations)."""
    if len(poses) == n:
        return poses.copy()
    from scipy.spatial.transform import Rotation, Slerp

    src, dst = np.linspace(0, 1, len(poses)), np.linspace(0, 1, n)
    out = np.repeat(np.eye(4)[None], n, axis=0)
    out[:, :3, 3] = np.column_stack([np.interp(dst, src, poses[:, j, 3]) for j in range(3)])
    out[:, :3, :3] = Slerp(src, Rotation.from_matrix(poses[:, :3, :3]))(dst).as_matrix()
    return out


def tilt_pose(pose: np.ndarray, lat_deg: float, elev_deg: float) -> np.ndarray:
    """Rock the probe about its own lateral (x) and elevation (y) axes; keep the position."""
    out = np.array(pose, dtype=float, copy=True)
    out[:3, :3] = pose[:3, :3] @ rot_x(np.deg2rad(lat_deg)) @ rot_y(np.deg2rad(elev_deg))
    return out


def beam_dirs(poses: np.ndarray) -> np.ndarray:
    z = np.asarray(poses)[:, :3, 2]
    return z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-12)


class BeamNovelty:
    """Orientation novelty of a pose w.r.t. a set of real poses."""

    def __init__(self, real_poses: np.ndarray, radius_mm: float = 8.0):
        self.pos = np.asarray(real_poses)[:, :3, 3]
        self.z = beam_dirs(real_poses)
        self.tree = cKDTree(self.pos)
        self.radius_mm = radius_mm

    def __call__(self, pose: np.ndarray) -> tuple[float, float, int]:
        """``(min beam angle deg to real poses within radius, nearest distance mm, nearest idx)``."""
        p = pose[:3, 3]
        z = pose[:3, 2] / (np.linalg.norm(pose[:3, 2]) + 1e-12)
        near_mm, near_idx = self.tree.query(p)
        idx = self.tree.query_ball_point(p, self.radius_mm) or [int(near_idx)]
        cos = np.clip(self.z[idx] @ z, -1.0, 1.0)
        return float(np.degrees(np.arccos(cos.max()))), float(near_mm), int(near_idx)


def masked_ncc(a: np.ndarray, b: np.ndarray) -> float:
    """NCC over the jointly non-zero region of two fans."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = (a != 0) & (b != 0)
    if m.sum() < 16:
        return 0.0
    av, bv = a[m] - a[m].mean(), b[m] - b[m].mean()
    den = np.sqrt((av ** 2).sum() * (bv ** 2).sum())
    return float((av * bv).sum() / den) if den > 1e-12 else 0.0


@dataclass
class TiltConfig:
    lat_tilts_deg: tuple[float, ...] = (-24, -16, -8, 8, 16, 24)   # in-plane fan (about x)
    elev_tilts_deg: tuple[float, ...] = (-12, 0, 12)               # out-of-plane rock (about y)
    per_line: int = 16              # poses per fanned sweep
    n_trajectories: int = 16        # sweeps to keep (most novel first)
    radius_mm: float = 8.0          # neighbourhood for orientation novelty
    min_inside: float = 0.9         # per-pose minimum fan coverage inside the volume
    min_valid_fraction: float = 0.8 # keep a sweep if this share of its poses is valid


def generate_tilt_trajectories(real_lines: dict[str, np.ndarray], coverage_fn, cfg: TiltConfig,
                               content_fn=None, log=print) -> dict:
    """Fan/tilt every real scan line and keep the most novel, renderable sweeps.

    Args:
        real_lines: ``{sweep_name: (N, 4, 4) T_cbct_from_probe mm}`` -- the calibrated poses.
        coverage_fn: ``pose -> fraction of the fan inside the volume``.
        content_fn: optional ``(pose, real_pose) -> content novelty`` (e.g. 1 - NCC of fans).

    Returns a dict ready for ``np.savez`` (key ``poses_cbct_mm`` + per-pose diagnostics) and a
    ``sweeps`` list of per-candidate summaries.
    """
    names = list(real_lines)
    real = np.concatenate([real_lines[k] for k in names])
    novelty = BeamNovelty(real, cfg.radius_mm)
    tilts = [(la, el) for la in cfg.lat_tilts_deg for el in cfg.elev_tilts_deg
             if not (abs(la) < 1e-6 and abs(el) < 1e-6)]

    cand, group, sweeps = [], [], []
    for name in names:
        base = resample_poses(real_lines[name], cfg.per_line)
        for la, el in tilts:
            cand += [tilt_pose(p, la, el) for p in base]
            group += [len(sweeps)] * len(base)
            sweeps.append({"source_sequence": name, "lat_deg": la, "elev_deg": el})
    cand, group = np.asarray(cand), np.asarray(group, np.int32)
    log(f"{len(cand)} candidate poses in {len(sweeps)} fanned sweeps "
        f"({len(names)} lines x {len(tilts)} tilts)")

    inside = np.array([coverage_fn(p) for p in cand], np.float32)
    nov = np.array([novelty(p)[:2] for p in cand], np.float32)
    beam_deg, near_mm = nov[:, 0], nov[:, 1]
    content = np.full(len(cand), np.nan, np.float32)
    if content_fn is not None:
        for i in np.flatnonzero(inside >= cfg.min_inside):
            content[i] = content_fn(cand[i], real[novelty(cand[i])[2]])

    for g, s in enumerate(sweeps):
        m = group == g
        valid = inside[m] >= cfg.min_inside
        s.update(trajectory_id=g, n_poses=int(m.sum()), n_valid=int(valid.sum()),
                 valid_fraction=float(valid.mean()),
                 mean_beam_novelty_deg=float(beam_deg[m].mean()),
                 mean_inside=float(inside[m].mean()), min_inside=float(inside[m].min()),
                 mean_content_novelty=_nanmean(content[m]))

    ok = [s for s in sweeps if s["valid_fraction"] >= cfg.min_valid_fraction]
    if len(ok) < cfg.n_trajectories:
        raise RuntimeError(f"only {len(ok)} sweeps pass valid_fraction >= {cfg.min_valid_fraction};"
                           " lower min_inside / min_valid_fraction or the tilt magnitudes")
    chosen = sorted(ok, key=lambda s: s["mean_beam_novelty_deg"], reverse=True)[:cfg.n_trajectories]
    chosen_ids = np.array([s["trajectory_id"] for s in chosen], np.int32)

    keep = np.isin(group, chosen_ids) & (inside >= cfg.min_inside)   # per-pose clipping
    order = np.lexsort((np.flatnonzero(keep), group[keep]))
    sel = np.flatnonzero(keep)[order]
    real_off = np.degrees(np.arccos(np.clip(beam_dirs(real) @ _unit(beam_dirs(real).mean(0)), -1, 1)))
    return {
        "poses_cbct_mm": cand[sel], "trajectory_id": group[sel], "inside_ratio": inside[sel],
        "beam_novelty_deg": beam_deg[sel], "nearest_existing_mm": near_mm[sel],
        "content_novelty": content[sel], "selected_candidate_ids": chosen_ids,
        "existing_pose_count": len(real), "real_beam_offset_deg": real_off.astype(np.float32),
        "sweeps": sweeps,
    }


def _nanmean(x: np.ndarray) -> float:
    return float(np.nanmean(x)) if np.isfinite(x).any() else float("nan")


def _unit(v: np.ndarray) -> np.ndarray:
    return v / (np.linalg.norm(v) + 1e-12)


def greedy_keyframes(poses: np.ndarray, dt_mm: float = 6.0, dr_deg: float = 15.0) -> list[int]:
    """De-duplicate a freehand sweep: keep a frame once the probe moved >= dt mm or dr deg."""
    keep = [0]
    for j in range(1, len(poses)):
        last = poses[keep[-1]]
        if (np.linalg.norm(poses[j][:3, 3] - last[:3, 3]) >= dt_mm
                or rotation_angle_deg(poses[j], last) >= dr_deg):
            keep.append(j)
    return keep
