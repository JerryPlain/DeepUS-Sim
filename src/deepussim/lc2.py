"""LC2 registration: refine the calibrated probe poses of a sweep against the CBCT.

**Metric.** US brightness is not a linear function of CBCT intensity, but *locally* a US patch
is well explained by a linear combination of the CBCT intensity and its gradient magnitude
(Wein et al., MICCAI 2008/2013)::

    US ~= a * CBCT + b * |grad CBCT| + c          (a, b, c fit per local window)

LC2 is the share of US variance this explains, averaged over windows weighted by their US
variance (textured regions count, black background does not). LC2 is in [0, 1].

**Search.** A small rigid correction ``C`` (3 rotations about a centre + 3 translations) is
applied in the CBCT frame, ``refined = C @ init``, and found with a bounded Powell search
(default +-15 mm / +-15 deg -- inside the expected calibration residual):

* :func:`register_global` -- ONE correction shared by every frame of the sweep (robust,
  recommended: the residual is a per-sweep placement error);
* :func:`register_per_frame` -- an independent correction per frame (flexible, but can
  "game" the metric by grazing the surface on low-texture data).

Always read LC2 together with the fan **tissue coverage** (:func:`fraction_inside`): LC2 up
while coverage goes down is gaming, not alignment.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import uniform_filter
from scipy.optimize import minimize

from .calib.fan import UsFan, unwrap_fan
from .calib.rig import T_WORLD_FROM_CBCT, probe_pose_cbct
from .data.sequence import Sequence
from .data.volume import Volume
from .geometry import make_transform, rot_x, rot_y, rot_z, translation
from .reslice import ProbeGeometry, fraction_inside, reslice_polar


# --------------------------------------------------------------------------- metric
def gradient_magnitude(img: np.ndarray) -> np.ndarray:
    gy, gx = np.gradient(np.asarray(img, dtype=float))
    return np.hypot(gx, gy)


def lc2_map(us: np.ndarray, ct: np.ndarray, patch: int = 9, eps: float = 1e-6):
    """Per-pixel windowed LC2 and its weight (the window's US variance)."""
    us, ct = np.asarray(us, float), np.asarray(ct, float)
    if us.shape != ct.shape:
        raise ValueError(f"us {us.shape} and ct {ct.shape} must match")
    g = gradient_magnitude(ct)
    # Unit global variance keeps each 2x2 window system well conditioned; LC2 is a ratio,
    # so the rescaling does not change it.
    ct = (ct - ct.mean()) / (ct.std() + eps)
    g = (g - g.mean()) / (g.std() + eps)

    def mean(x):
        return uniform_filter(x, size=patch, mode="nearest")

    Eu, Ec, Eg = mean(us), mean(ct), mean(g)
    Scc, Sgg, Scg = mean(ct * ct) - Ec * Ec, mean(g * g) - Eg * Eg, mean(ct * g) - Ec * Eg
    Scu, Sgu, Suu = mean(ct * us) - Ec * Eu, mean(g * us) - Eg * Eu, mean(us * us) - Eu * Eu

    det = Scc * Sgg - Scg * Scg                      # 2x2 normal equations, Cramer's rule
    ok = np.abs(det) > eps
    det = np.where(ok, det, 1.0)
    a = np.where(ok, (Sgg * Scu - Scg * Sgu) / det, 0.0)
    b = np.where(ok, (Scc * Sgu - Scg * Scu) / det, 0.0)
    lc2 = np.clip((a * Scu + b * Sgu) / (Suu + eps), 0.0, 1.0)
    return lc2, np.clip(Suu, 0.0, None)


def lc2_similarity(us: np.ndarray, ct: np.ndarray, patch: int = 9,
                   mask: np.ndarray | None = None, eps: float = 1e-6) -> float:
    """Scalar LC2: US-variance-weighted mean of the windowed explained variance."""
    lc2, w = lc2_map(us, ct, patch=patch, eps=eps)
    if mask is not None:
        w = w * np.asarray(mask, dtype=float)
    wsum = float(w.sum())
    return float((w * lc2).sum() / wsum) if wsum > eps else 0.0


# --------------------------------------------------------------------------- problem
@dataclass
class FrameTarget:
    index: int               # frame index in the sweep
    us_polar: np.ndarray     # real US unwrapped onto the polar grid
    init_pose: np.ndarray    # calibrated T_cbct_from_probe (mm)


@dataclass
class LC2Problem:
    """CBCT + polar fan + the frames of one sweep to score poses against."""

    volume: Volume
    geom: ProbeGeometry
    frames: list[FrameTarget] = field(default_factory=list)

    def cbct_polar(self, pose: np.ndarray) -> np.ndarray:
        return reslice_polar(self.volume, pose, self.geom)

    def score(self, pose: np.ndarray, us_polar: np.ndarray) -> float:
        return lc2_similarity(us_polar, self.cbct_polar(pose))

    def coverage(self, pose: np.ndarray) -> float:
        return fraction_inside(self.cbct_polar(pose))


def build_problem(volume: Volume, seq: Sequence, fan: UsFan, n_frames: int = 10,
                  T_world_from_cbct: np.ndarray = T_WORLD_FROM_CBCT,
                  n_ax: int = 512, n_lat: int = 256) -> LC2Problem:
    """Pick ``n_frames`` evenly spaced contact frames and their calibrated init poses."""
    geom = fan.to_probe_geometry(n_ax=n_ax, n_lat=n_lat)
    idx = seq.contact_indices
    sel = idx[np.linspace(0, len(idx) - 1, min(n_frames, len(idx)), dtype=int)]
    frames = [FrameTarget(index=int(i),
                          us_polar=unwrap_fan(seq.images[i], fan, n_ax=n_ax, n_lat=n_lat),
                          init_pose=probe_pose_cbct(seq.poses[i], T_world_from_cbct))
              for i in sel]
    return LC2Problem(volume=volume, geom=geom, frames=frames)


# --------------------------------------------------------------------------- search
def correction_matrix(params, center) -> np.ndarray:
    """Rigid correction from ``[rx, ry, rz (deg), tx, ty, tz (mm)]``, rotating about ``center``.

    Rotating about a point in the imaged region (not the far CBCT origin) keeps rotation and
    translation nearly decoupled, so the bounded search is well behaved.
    """
    rx, ry, rz, tx, ty, tz = params
    R = rot_z(np.deg2rad(rz)) @ rot_y(np.deg2rad(ry)) @ rot_x(np.deg2rad(rx))
    c = np.asarray(center, dtype=float)
    return translation([tx, ty, tz]) @ translation(c) @ make_transform(R, np.zeros(3)) @ translation(-c)


def _bounds(max_rot_deg: float, max_trans_mm: float):
    return [(-max_rot_deg, max_rot_deg)] * 3 + [(-max_trans_mm, max_trans_mm)] * 3


def register_global(problem: LC2Problem, max_trans_mm: float = 15.0, max_rot_deg: float = 15.0,
                    maxiter: int = 80) -> dict:
    """One shared correction maximising the mean LC2 over all frames of the sweep."""
    frames = problem.frames
    center = np.mean([f.init_pose[:3, 3] for f in frames], axis=0)

    def neg_mean_lc2(p):
        C = correction_matrix(p, center)
        return -float(np.mean([problem.score(C @ f.init_pose, f.us_polar) for f in frames]))

    res = minimize(neg_mean_lc2, np.zeros(6), method="Powell",
                   bounds=_bounds(max_rot_deg, max_trans_mm),
                   options={"maxiter": maxiter, "xtol": 0.5, "ftol": 1e-3})
    C = correction_matrix(res.x, center)
    refined = [C @ f.init_pose for f in frames]
    return {
        "indices": np.array([f.index for f in frames]),
        "params": np.asarray(res.x),
        "correction": C,
        "refined_poses": np.stack(refined),
        "lc2_before": np.array([problem.score(f.init_pose, f.us_polar) for f in frames]),
        "lc2_after": np.array([problem.score(p, f.us_polar) for p, f in zip(refined, frames)]),
        "inside_before": np.array([problem.coverage(f.init_pose) for f in frames]),
        "inside_after": np.array([problem.coverage(p) for p in refined]),
    }


def register_per_frame(problem: LC2Problem, max_trans_mm: float = 15.0,
                       max_rot_deg: float = 15.0, maxiter: int = 60) -> dict:
    """An independent correction per frame (diagnostic; prone to surface grazing)."""
    out = {k: [] for k in ("indices", "params", "refined_poses", "lc2_before", "lc2_after",
                           "inside_before", "inside_after")}
    for f in problem.frames:
        center = f.init_pose[:3, 3]

        def neg_lc2(p, f=f, center=center):
            return -problem.score(correction_matrix(p, center) @ f.init_pose, f.us_polar)

        res = minimize(neg_lc2, np.zeros(6), method="Powell", bounds=_bounds(max_rot_deg, max_trans_mm),
                       options={"maxiter": maxiter, "xtol": 0.5, "ftol": 1e-3})
        refined = correction_matrix(res.x, center) @ f.init_pose
        for k, v in (("indices", f.index), ("params", res.x), ("refined_poses", refined),
                     ("lc2_before", problem.score(f.init_pose, f.us_polar)),
                     ("lc2_after", -res.fun), ("inside_before", problem.coverage(f.init_pose)),
                     ("inside_after", problem.coverage(refined))):
            out[k].append(v)
    return {k: np.asarray(v) for k, v in out.items()}


# --------------------------------------------------------------------------- results
def load_registration(path) -> dict:
    """Load a ``<scan>_lc2.npz`` written by ``scripts/register_lc2.py``."""
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def refined_sweep_poses(seq: Sequence, correction: np.ndarray,
                        T_world_from_cbct: np.ndarray = T_WORLD_FROM_CBCT) -> np.ndarray:
    """LC2-refined ``T_cbct_from_probe`` (mm) for EVERY frame of a sweep.

    The global correction is one rigid transform per sweep, so it applies to all frames, not
    only the registered subset.
    """
    return np.stack([correction @ probe_pose_cbct(T, T_world_from_cbct) for T in seq.poses])
