"""Genesis scene: a Franka Research 3 with the real US probe pressing on the phantom.

The physics supplies what the CBCT cannot: *reachable* probe poses and a realistic *contact
force*. Genesis works in metres in the robot/world frame; poses are bridged to the CBCT
frame (mm) by the placement in :mod:`deepussim.calib.rig`.

Robot model: the vendored MuJoCo-Menagerie FR3 (Apache-2.0, ``assets/franka_fr3``). It ends
at ``fr3_link7``; the flange sits 0.107 m further along +z. The recorded poses are those of the
Franka *hand* frame, which starts at the flange, so IK drives ``fr3_link7`` with
``probe_offset = trans(0, 0, 0.107) . T_FLANGE_FROM_EE . T_EE_FROM_PROBE``. The mesh of the probe
(convex hull of the real shell) sits in the MJCF where this chain puts it: the middle of its face at
the origin of the probe frame, its wide side along the image.

Genesis is imported lazily, so the rest of the package never needs it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..calib.rig import T_EE_FROM_PROBE, T_FLANGE_FROM_EE
from ..geometry import compose, invert, mat_to_quat, pose_from_pos_quat, translation

FR3_MJCF = Path(__file__).resolve().parent / "assets" / "franka_fr3" / "fr3.xml"
FR3_HOME = np.array([0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853])  # model keyframe
_GS_INITIALIZED = False


def require_genesis():
    try:
        import genesis as gs  # type: ignore
    except ImportError as e:  # pragma: no cover
        raise ImportError("Genesis is not installed: pip install genesis-world "
                          "(Python 3.10-3.12), or use the Apptainer image.") from e
    return gs


def outer_surface(path, faces: int, cache_dir) -> Path:
    """The outer skin of a segmented body (its largest connected part), simplified; kept in ``cache_dir``.

    A surface exported from a thresholded CBCT also holds thousands of small shells inside the body.
    """
    import trimesh

    path = Path(path)
    out = Path(cache_dir) / f"{path.stem}_outer_{faces // 1000}k.stl"
    if not out.exists():
        mesh = max(trimesh.load(path).split(only_watertight=False), key=lambda m: len(m.faces))
        if len(mesh.faces) > faces:
            mesh = mesh.simplify_quadric_decimation(face_count=faces)
        out.parent.mkdir(parents=True, exist_ok=True)
        mesh.export(out)
    return out


def _np(x) -> np.ndarray:
    for attr in ("detach", "cpu"):
        if hasattr(x, attr):
            x = getattr(x, attr)()
    return np.asarray(x)


@dataclass
class SceneConfig:
    backend: str = "gpu"
    phantom_mesh: str | None = None            # closed surface (see outer_surface); None -> a box phantom
    phantom_scale: float = 0.001               # mm mesh -> m
    phantom_pos: tuple = (0.55, 0.0, 0.04)
    phantom_quat: tuple = (1.0, 0.0, 0.0, 0.0)  # wxyz
    phantom_size: tuple = (0.2, 0.2, 0.08)     # box phantom (m)
    # touch the skin itself: Genesis would take the convex hull, which stands 5 mm off it where we scanned
    phantom_collision: dict = field(default_factory=lambda: dict(convexify=False, decimate_face_num=20000))
    dt: float = 1e-2
    contact_timeconst: float | None = 0.5      # soft contact: 5 N press the probe 2 mm deep, as in the real phantom
    phantom_color: tuple | None = None         # RGB in [0, 1]; None = Genesis default
    show_viewer: bool = False
    camera_pos: tuple = (1.4, -1.0, 0.9)
    camera_lookat: tuple = (0.45, 0.0, 0.1)
    camera: dict | None = None                 # offscreen camera: res, pos, lookat, fov
    extras: list = field(default_factory=list)  # callables (gs, scene) -> None, e.g. a table
    vis: dict | None = None                    # gs.options.VisOptions fields (display only), e.g. shadow
    ee_link: str = "fr3_link7"
    probe_offset: np.ndarray = field(
        default_factory=lambda: compose(translation([0.0, 0.0, 0.107]), T_FLANGE_FROM_EE, T_EE_FROM_PROBE))
    home_qpos: np.ndarray = field(default_factory=lambda: FR3_HOME.copy())


class UltrasoundScene:
    """``build()`` -> ``reset()`` -> ``servo_to_force(T)`` -> ``probe_pose()`` / ``contact_force()``."""

    def __init__(self, cfg: SceneConfig | None = None):
        self.cfg = cfg or SceneConfig()
        self._scene = self._robot = self._ee = self._camera = None
        self._dofs = np.arange(7)

    def build(self) -> UltrasoundScene:
        global _GS_INITIALIZED
        gs = require_genesis()
        if not _GS_INITIALIZED:
            gs.init(backend=gs.gpu if self.cfg.backend == "gpu" else gs.cpu)
            _GS_INITIALIZED = True
        c = self.cfg
        self._scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=c.dt),
            rigid_options=(gs.options.RigidOptions(constraint_timeconst=c.contact_timeconst)
                           if c.contact_timeconst is not None else None),
            viewer_options=gs.options.ViewerOptions(camera_pos=c.camera_pos,
                                                    camera_lookat=c.camera_lookat, camera_fov=40),
            vis_options=gs.options.VisOptions(**c.vis) if c.vis else None,
            show_viewer=c.show_viewer,
        )
        self._scene.add_entity(gs.morphs.Plane())
        if c.phantom_mesh:
            morph = gs.morphs.Mesh(file=c.phantom_mesh, fixed=True, scale=c.phantom_scale,
                                   pos=c.phantom_pos, quat=c.phantom_quat, align=False, **c.phantom_collision)
        else:
            morph = gs.morphs.Box(size=c.phantom_size, pos=c.phantom_pos, quat=c.phantom_quat,
                                  fixed=True)
        style = {"surface": gs.surfaces.Default(color=c.phantom_color)} if c.phantom_color else {}
        self._scene.add_entity(morph, **style)
        for add in c.extras:
            add(gs, self._scene)
        self._robot = self._scene.add_entity(gs.morphs.MJCF(file=str(FR3_MJCF)))
        if c.camera:
            self._camera = self._scene.add_camera(GUI=False, **c.camera)
        self._scene.build()
        self._ee = self._robot.get_link(c.ee_link)
        return self

    # ---- control -----------------------------------------------------------------------
    def reset(self) -> None:
        self._robot.set_dofs_position(np.asarray(self.cfg.home_qpos, dtype=float))
        self.step(20)

    def step(self, n: int = 1) -> None:
        for _ in range(int(n)):
            self._scene.step()

    def set_probe_pose(self, T_world_from_probe: np.ndarray) -> None:
        """IK the arm so the probe lands on ``T_world_from_probe`` (m)."""
        T_ee = compose(np.asarray(T_world_from_probe, float), invert(self.cfg.probe_offset))
        q = _np(self._robot.inverse_kinematics(link=self._ee, pos=T_ee[:3, 3],
                                               quat=mat_to_quat(T_ee[:3, :3])))
        self._robot.control_dofs_position(q[self._dofs], self._dofs)

    def servo_to_force(self, T_world_from_probe: np.ndarray, target_n: float = 5.0,
                       gain_m_per_n: float = 2e-4, tol_n: float = 1.0, approach_steps: int = 120,
                       settle_steps: int = 15, max_iter: int = 120, backoff_m: float = 0.10) -> float:
        """Approach from above, then adjust the press depth until ``|f| ~ target_n``.

        A fixed-depth press gives unphysical 10^2-10^3 N; a proportional depth-vs-force loop
        holds a realistic few-N contact. Returns the achieved force magnitude (N).
        """
        T = np.asarray(T_world_from_probe, float)
        axial = T[:3, 2] / (np.linalg.norm(T[:3, 2]) + 1e-12)
        approach = T.copy()
        approach[:3, 3] -= backoff_m * axial
        self.set_probe_pose(approach)
        self.step(approach_steps)
        depth, f = 0.0, 0.0
        for _ in range(max_iter):
            target = T.copy()
            target[:3, 3] += depth * axial
            self.set_probe_pose(target)
            self.step(settle_steps)
            f = float(np.linalg.norm(self.contact_force()))
            if abs(target_n - f) <= tol_n:
                break
            depth = float(np.clip(depth + gain_m_per_n * (target_n - f), -0.03, 0.03))
        return f

    def set_camera(self, pos, lookat) -> None:
        """Move the offscreen camera (``SceneConfig.camera``)."""
        self._camera.set_pose(pos=tuple(pos), lookat=tuple(lookat), up=(0.0, 0.0, 1.0))

    def render(self) -> np.ndarray:
        """RGB frame ``(H, W, 3)`` uint8 from the offscreen camera (``SceneConfig.camera``)."""
        if self._camera is None:
            raise RuntimeError("no camera: pass SceneConfig(camera=dict(res=..., pos=..., lookat=...))")
        out = self._camera.render()
        rgb = out[0] if isinstance(out, (tuple, list)) else out
        return np.asarray(rgb)[..., :3].astype(np.uint8)

    # ---- readouts ----------------------------------------------------------------------
    def probe_pose(self) -> np.ndarray:
        """Achieved probe pose in the world (m)."""
        T_ee = pose_from_pos_quat(_np(self._ee.get_pos()), _np(self._ee.get_quat()))
        return compose(T_ee, self.cfg.probe_offset)

    def contact_force(self) -> np.ndarray:
        """Net contact force on the robot (N): the probe is the only part that touches anything."""
        return _np(self._robot.get_links_net_contact_force()).reshape(-1, 3).sum(0).astype(float)

    def in_contact(self, threshold_n: float = 0.1) -> bool:
        return bool(np.linalg.norm(self.contact_force()) >= threshold_n)
