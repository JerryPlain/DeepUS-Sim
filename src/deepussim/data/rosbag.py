"""Extract a robotic US sweep from a ROS1 bag (pure Python, no ROS install).

Each bag carries two topics::

    /frame_grabber/us_img    sensor_msgs/Image          8UC3, 660x880  -> B-mode frame
    /fr3/state/current_pose  geometry_msgs/PoseStamped  frame 'base'   -> T_base_from_ee (m)

The pose stream (~94 Hz) is denser than the image stream (~15 Hz), so every image is
matched to the *nearest pose by header stamp*. A picture is stamped when the computer receives it,
about half a second after the probe took it: :func:`~deepussim.data.sequence.load_sequence` corrects
that, the file keeps what was recorded. Dark frames (probe lifted, no acoustic
coupling) are tagged ``contact=False`` -- never silently dropped -- so they remain
available as negatives.

Requires ``pip install rosbags``.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..geometry import pose_from_pos_quat
from .sequence import Sequence

IMAGE_TOPIC = "/frame_grabber/us_img"
POSE_TOPIC = "/fr3/state/current_pose"


def pose_matrix_from_ros(pos_xyz, quat_xyzw) -> np.ndarray:
    """``T_base_from_ee`` from a ROS position + ``(x, y, z, w)`` quaternion."""
    x, y, z, w = (float(v) for v in quat_xyzw)
    return pose_from_pos_quat(np.asarray(pos_xyz, dtype=float), (w, x, y, z))


def nearest_indices(query_t: np.ndarray, ref_t: np.ndarray) -> np.ndarray:
    """Index of the closest value in sorted ``ref_t`` for every ``query_t``."""
    ref_t, query_t = np.asarray(ref_t, float), np.asarray(query_t, float)
    pos = np.clip(np.searchsorted(ref_t, query_t), 1, len(ref_t) - 1)
    left, right = ref_t[pos - 1], ref_t[pos]
    return np.where(query_t - left <= right - query_t, pos - 1, pos)


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Rec.601 luminance (the B-mode frame carries a coloured overlay)."""
    a = np.asarray(image)
    if a.ndim == 2:
        return a.astype(np.uint8)
    rgb = a[..., :3].astype(float)
    return (rgb @ [0.299, 0.587, 0.114]).round().clip(0, 255).astype(np.uint8)


def _decode_image(msg) -> np.ndarray:
    h, w = int(msg.height), int(msg.width)
    buf = np.frombuffer(msg.data, dtype=np.uint8)
    ch = max(1, buf.size // (h * w))
    return to_grayscale(buf.reshape(h, w, ch) if ch > 1 else buf.reshape(h, w))


def _stamp(stamp) -> float:
    return float(stamp.sec) + float(getattr(stamp, "nanosec", getattr(stamp, "nsec", 0))) * 1e-9


def extract_sequence(bag_path, dark_threshold: float = 6.0, max_sync_dt_s: float | None = None,
                     image_topic: str = IMAGE_TOPIC, pose_topic: str = POSE_TOPIC) -> Sequence:
    """Read one bag into a pose-synced, contact-tagged :class:`Sequence`."""
    from rosbags.highlevel import AnyReader

    bag_path = Path(bag_path)
    img_t, imgs, pose_t, poses = [], [], [], []
    with AnyReader([bag_path]) as reader:
        conns = [c for c in reader.connections if c.topic in (image_topic, pose_topic)]
        for conn, _, raw in reader.messages(connections=conns):
            msg = reader.deserialize(raw, conn.msgtype)
            t = _stamp(msg.header.stamp)
            if conn.topic == image_topic:
                img_t.append(t)
                imgs.append(_decode_image(msg))
            else:
                p, q = msg.pose.position, msg.pose.orientation
                pose_t.append(t)
                poses.append(pose_matrix_from_ros((p.x, p.y, p.z), (q.x, q.y, q.z, q.w)))
    if not img_t or not pose_t:
        raise ValueError(f"{bag_path}: missing {image_topic!r} or {pose_topic!r} messages")

    order = np.argsort(pose_t)
    pose_t = np.asarray(pose_t)[order]
    poses = np.asarray(poses)[order]
    img_t = np.asarray(img_t)
    nn = nearest_indices(img_t, pose_t)
    sync_dt = np.abs(img_t - pose_t[nn])
    keep = np.ones(len(img_t), bool) if max_sync_dt_s is None else sync_dt <= max_sync_dt_s

    images = np.stack(imgs)[keep]
    mean_int = images.reshape(len(images), -1).mean(1)
    return Sequence(
        name=bag_path.stem, images=images, poses=poses[nn[keep]],
        contact=mean_int >= dark_threshold,
        extra={"stamps": img_t[keep], "mean_intensity": mean_int, "sync_dt_s": sync_dt[keep]},
    )
