"""Rigid-body geometry: SE(3) transforms, rotations and quaternions.

Convention
----------
A pose is a 4x4 homogeneous matrix ``T_a_from_b`` that maps a point expressed in frame
``b`` into frame ``a``::

    p_a = T_a_from_b @ p_b            (p = [x, y, z, 1])

so composition reads left to right and adjacent frame names cancel::

    T_a_from_c = T_a_from_b @ T_b_from_c

Quaternions are scalar-first ``(w, x, y, z)`` (the Genesis convention).
"""
from __future__ import annotations

import numpy as np

Array = np.ndarray


# --------------------------------------------------------------------------- transforms
def make_transform(R: Array, t) -> Array:
    """Assemble a 4x4 transform from a 3x3 rotation and a 3-vector translation."""
    R = np.asarray(R, dtype=float)
    if R.shape != (3, 3):
        raise ValueError(f"R must be 3x3, got {R.shape}")
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(t, dtype=float).reshape(3)
    return T


def translation(t) -> Array:
    """Pure-translation 4x4 transform."""
    return make_transform(np.eye(3), t)


def invert(T: Array) -> Array:
    """Inverse of a rigid transform (transpose the rotation, re-map the translation)."""
    T = np.asarray(T, dtype=float)
    R, t = T[:3, :3], T[:3, 3]
    out = np.eye(4)
    out[:3, :3] = R.T
    out[:3, 3] = -R.T @ t
    return out


def compose(*transforms: Array) -> Array:
    """Left-to-right product: ``compose(A, B, C) == A @ B @ C``."""
    out = np.eye(4)
    for T in transforms:
        out = out @ np.asarray(T, dtype=float)
    return out


def apply(T: Array, points: Array) -> Array:
    """Transform ``(N, 3)`` or ``(3,)`` points; returns the same shape."""
    pts = np.asarray(points, dtype=float)
    single = pts.ndim == 1
    pts = np.atleast_2d(pts)
    out = pts @ np.asarray(T, dtype=float)[:3, :3].T + np.asarray(T, dtype=float)[:3, 3]
    return out[0] if single else out


def is_rigid(T: Array, tol: float = 1e-6) -> bool:
    """True if the upper-left 3x3 block is a proper rotation."""
    R = np.asarray(T, dtype=float)[:3, :3]
    return bool(np.allclose(R @ R.T, np.eye(3), atol=tol) and abs(np.linalg.det(R) - 1.0) < tol)


def meters_to_mm(T_m: Array) -> Array:
    """Re-express a pose's translation in millimetres (rotation unchanged)."""
    T = np.asarray(T_m, dtype=float).copy()
    T[:3, 3] *= 1000.0
    return T


def mm_to_meters(T_mm: Array) -> Array:
    """Inverse of :func:`meters_to_mm`."""
    T = np.asarray(T_mm, dtype=float).copy()
    T[:3, 3] /= 1000.0
    return T


# --------------------------------------------------------------------------- rotations
def rot_x(theta: float) -> Array:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def rot_y(theta: float) -> Array:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def rot_z(theta: float) -> Array:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def rotation_angle_deg(A: Array, B: Array) -> float:
    """Geodesic angle (deg) between the rotations of two poses."""
    c = (np.trace(np.asarray(A)[:3, :3].T @ np.asarray(B)[:3, :3]) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def unit(v: Array) -> Array:
    """Unit vector along ``v``."""
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    if n < 1e-12:
        raise ValueError("cannot normalise a zero-length vector")
    return v / n


# --------------------------------------------------------------------------- quaternions
def quat_to_mat(q) -> Array:
    """Scalar-first unit quaternion ``(w, x, y, z)`` -> 3x3 rotation."""
    q = np.asarray(q, dtype=float)
    w, x, y, z = q / (np.linalg.norm(q) + 1e-12)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def mat_to_quat(R) -> Array:
    """3x3 rotation -> scalar-first unit quaternion ``(w, x, y, z)`` (Shepperd's method)."""
    R = np.asarray(R, dtype=float)[:3, :3]
    tr = np.trace(R)
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2.0
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    elif R[0, 0] >= R[1, 1] and R[0, 0] >= R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        q = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif R[1, 1] >= R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    q = np.asarray(q)
    return q / (np.linalg.norm(q) + 1e-12)


def pose_from_pos_quat(pos, quat) -> Array:
    """4x4 transform from a position and a scalar-first quaternion."""
    return make_transform(quat_to_mat(quat), pos)
