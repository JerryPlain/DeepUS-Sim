#!/usr/bin/env python
"""Animate a robotic scan: the FR3 sweeps the phantom in Genesis, next to the simulated US.

    python scripts/render_scan_animation.py --mesh data/cbct/phantom_surface.stl \\
        --ckpt runs/physics_refined/generator.pt --out docs/assets/scan       # -> scan.gif

The probe follows a recorded sweep (mapped into the robot world through the rig calibration),
force-servoed onto the phantom. For every frame the US is rendered at the pose the
robot actually reached, with the projected liver label. One robot simulates faster on a CPU than on
a GPU; the camera needs EGL (a GPU, or Mesa). ``--preview`` renders a single frame to tune the camera.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np

from _common import CBCT, FAN, LABELS, SEQUENCES
from deepussim.calib import T_WORLD_FROM_CBCT, Rig, UsFan
from deepussim.data import load_sequence, load_volume
from deepussim.geometry import invert, mat_to_quat, meters_to_mm, mm_to_meters
from deepussim.labels import LIVER
from deepussim.reslice import cbct_on_us_grid, labels_on_us_grid
from deepussim.viz.display import crop_box, smooth_mask, stretch
from generate_dataset import make_renderer

SKIN = (0.93, 0.79, 0.69)
TABLE = (0.32, 0.34, 0.38)
CYAN = np.array([0x66, 0xCC, 0xEE]) / 255.0


def world_bounds(mesh_path: Path) -> np.ndarray:
    import trimesh

    v = trimesh.load(mesh_path).vertices / 1000.0
    w = (T_WORLD_FROM_CBCT @ np.c_[v, np.ones(len(v))].T).T[:, :3]
    return np.stack([w.min(0), w.max(0)])


def us_panel(us, liver, support, box, height):
    """US crop with the liver outline, as uint8 RGB of the given height."""
    from PIL import Image
    from scipy.ndimage import binary_dilation

    rgb = np.repeat(stretch(us, support)[..., None], 3, axis=2)
    m = smooth_mask(liver) & support
    rgb[m] = 0.78 * rgb[m] + 0.22 * CYAN
    edge = binary_dilation(m, iterations=2) & ~m & support          # outline just outside the label
    rgb[edge] = CYAN
    img = Image.fromarray((rgb[box] * 255).astype(np.uint8))
    return np.asarray(img.resize((round(img.width * height / img.height), height), Image.LANCZOS))


def compose(sim: np.ndarray, us: np.ndarray, force: float, idx: int, n: int, font_path: str) -> np.ndarray:
    from PIL import Image, ImageDraw, ImageFont

    H = sim.shape[0]
    gap, head, foot = 12, 34, 30
    W = sim.shape[1] + gap + us.shape[1]
    canvas = Image.new("RGB", (W, H + head + foot), (255, 255, 255))
    canvas.paste(Image.fromarray(sim), (0, head))
    canvas.paste(Image.fromarray(us), (sim.shape[1] + gap, head + (H - us.shape[0]) // 2))
    d = ImageDraw.Draw(canvas)
    f = ImageFont.truetype(font_path, 19)
    fs = ImageFont.truetype(font_path, 16)
    d.text((8, 7), "Genesis: Franka FR3 scanning the CBCT phantom", fill=(34, 34, 34), font=f)
    d.text((sim.shape[1] + gap + 8, 7), "Simulated US + free liver label", fill=(34, 34, 34), font=f)
    y = head + H + foot // 2                                  # footer: force readout and progress
    d.text((8, y), f"contact force {force:4.1f} N", fill=(34, 34, 34), font=fs, anchor="lm")
    x0, x1 = 230, W - 10
    d.rectangle((x0, y - 2, x1, y + 2), fill=(225, 228, 233))
    d.rectangle((x0, y - 2, x0 + int((x1 - x0) * (idx + 1) / n), y + 2), fill=(0x44, 0x77, 0xAA))
    return np.asarray(canvas)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sequence", default="scan1")
    ap.add_argument("--mesh", type=Path, required=True, help="phantom surface STL (CBCT mm)")
    ap.add_argument("--renderer", choices=("cut", "physics", "physics-refined"), default="physics-refined")
    ap.add_argument("--ckpt", type=Path, help="generator.pt of that renderer (not for physics)")
    ap.add_argument("--frames", type=int, default=48)
    ap.add_argument("--force-n", type=float, default=5.0, help="contact force to hold (N)")
    ap.add_argument("--res", type=int, nargs=2, default=(640, 480), metavar=("W", "H"))
    ap.add_argument("--cam-offset", type=float, nargs=3, default=(0.85, -1.05, 0.70),
                    help="camera position relative to the scanned region (m)")
    ap.add_argument("--fov", type=float, default=36.0)
    ap.add_argument("--faces", type=int, default=150_000, help="decimate the body surface to this")
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--backend", choices=("cpu", "gpu"), default="cpu")
    ap.add_argument("--preview", action="store_true", help="render only the first frame")
    ap.add_argument("--volume", type=Path, default=CBCT)
    ap.add_argument("--labels", type=Path, default=LABELS)
    ap.add_argument("--sequences", type=Path, default=SEQUENCES)
    ap.add_argument("--fan", type=Path, default=FAN)
    ap.add_argument("--out", type=Path, default=Path("docs/assets/scan"))
    args = ap.parse_args()
    if args.renderer != "physics" and args.ckpt is None:
        ap.error(f"--renderer {args.renderer} needs --ckpt")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

    from matplotlib import font_manager
    from PIL import Image

    from deepussim.sim import SceneConfig, UltrasoundScene, outer_surface

    volume, labels, fan = load_volume(args.volume), load_volume(args.labels), UsFan.load(args.fan)
    seq = load_sequence(args.sequences / f"{args.sequence}.npz")
    poses = Rig().poses_cbct(seq.poses, args.sequence)
    idx = seq.contact_indices
    idx = idx[np.linspace(0, len(idx) - 1, 1 if args.preview else args.frames).astype(int)]
    targets = [T_WORLD_FROM_CBCT @ mm_to_meters(poses[i]) for i in idx]

    mesh = outer_surface(args.mesh, args.faces, args.out.parent / ".cache")
    lo, hi = world_bounds(mesh)
    look = np.mean([T[:3, 3] for T in targets], axis=0)
    look[:2] = 0.65 * look[:2]                    # between the robot base and the scanned region
    look[2] = 0.5 * (look[2] + hi[2]) + 0.10
    T = T_WORLD_FROM_CBCT

    def table(gs, scene):
        size = (hi[0] - lo[0] + 0.12, hi[1] - lo[1] + 0.12, max(lo[2], 0.02))
        scene.add_entity(gs.morphs.Box(size=size, pos=((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, size[2] / 2),
                                       fixed=True, collision=False), surface=gs.surfaces.Default(color=TABLE))

    scene = UltrasoundScene(SceneConfig(
        backend=args.backend, phantom_mesh=str(mesh), phantom_pos=tuple(T[:3, 3]),
        phantom_quat=tuple(mat_to_quat(T[:3, :3])), phantom_color=SKIN, extras=[table],
        camera=dict(res=tuple(args.res), pos=tuple(look + np.asarray(args.cam_offset)),
                    lookat=tuple(look), fov=args.fov))).build()
    scene.reset()

    render_us = make_renderer(args.renderer, args.ckpt, fan)
    support = fan.support_mask()
    box = crop_box(support)
    font = font_manager.findfont(font_manager.FontProperties(family="cmr10"))

    frames, depth = [], 0.0
    for k, target in enumerate(targets):
        axial = target[:3, 2] / np.linalg.norm(target[:3, 2])
        if k == 0:                                   # approach from above and land on the skin
            scene.servo_to_force(target, target_n=args.force_n)
            depth = float((scene.probe_pose()[:3, 3] - target[:3, 3]) @ axial)
        for _ in range(100):                         # follow the sweep; how deep decides about the force
            cmd = target.copy()
            cmd[:3, 3] += depth * axial
            scene.set_probe_pose(cmd)
            scene.step(10)
            force = float(np.linalg.norm(scene.contact_force()))
            if abs(args.force_n - force) < 0.5:
                break
            depth = float(np.clip(depth + 1e-4 * (args.force_n - force), -0.03, 0.03))
        achieved = scene.probe_pose()
        pose = meters_to_mm(invert(T_WORLD_FROM_CBCT) @ achieved)
        us = render_us(cbct_on_us_grid(volume, pose, fan))
        panel = us_panel(us, labels_on_us_grid(labels, pose, fan) == LIVER, support, box, args.res[1])
        frames.append(compose(scene.render(), panel, force, k, len(targets), font))
        print(f"frame {k + 1}/{len(targets)}  |F| = {force:.1f} N", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.preview:
        Image.fromarray(frames[0]).save(args.out.with_suffix(".png"))
        print(f"wrote {args.out.with_suffix('.png')}")
        return
    imgs = [Image.fromarray(f).quantize(colors=128, method=Image.MEDIANCUT) for f in frames]
    imgs[0].save(args.out.with_suffix(".gif"), save_all=True, append_images=imgs[1:],
                 duration=int(1000 / args.fps), loop=0, optimize=True)
    print(f"wrote {args.out.with_suffix('.gif')}")


if __name__ == "__main__":
    main()
