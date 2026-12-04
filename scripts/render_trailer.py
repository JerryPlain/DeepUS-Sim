#!/usr/bin/env python
"""Render the trailer: the simulated scan, the real robot, and what the probe sees.

One continuous take, 15 s:

    0 - 6.5 s    the simulation alone. The FR3 in Genesis replays a recorded, LC2-registered sweep
                 (``--sequence``) over the phantom surface built from its CBCT, force-servoed onto
                 the skin; the camera circles the scene once and comes down to the side the real
                 set-up was filmed from
    6.5 - 7.4 s  the real robot slides in beside it: a phone video of data collection from that side
                 (not the same sweep)
    10 - 10.7 s  below the simulation, at the sweep's current recorded frame: the CBCT resliced on the
                 US display grid, the physics-based US of that slice, the learned (CUT) US, and the
                 real B-mode recorded there

The sweep keeps its recorded timing; Genesis takes 5 ms steps, 6 per frame at 30 fps and 3 at 60. Display-only: colours,
the backdrop, the camera, the US plane drawn where it cuts the body (the CBCT there, perspective-
mapped from the probe pose the robot reached, drawn over the body) and the probe's path on the skin.
Captions sit in the letterbox bars.

    python scripts/render_trailer.py --mesh data/cbct/phantom_surface.stl --real-video real.mov \\
        --cut runs/cut_paired/generator.pt --out docs/assets/trailer       # a GPU node adds shadows

writes ``<out>.mp4`` (1920 x 1080, or 3840 x 2160 with ``--scale 2``; 30 or 60 fps), ``<out>.gif`` (the picture only, for the README) and a
still ``<out>.png``. ``--preview T [T ...]`` renders a sheet of those frames instead.
"""
from __future__ import annotations

import argparse
import math
import os
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_dilation
from scipy.spatial.transform import Rotation, Slerp

from _common import CBCT, FAN, LC2_DIR, SEQUENCES, lc2_path
from deepussim.calib import T_WORLD_FROM_CBCT, UsFan
from deepussim.data import load_sequence, load_volume
from deepussim.geometry import mat_to_quat, mm_to_meters
from deepussim.lc2 import load_registration, refined_sweep_poses
from deepussim.render.physics import render_display
from deepussim.reslice import cbct_on_us_grid
from render_scan_animation import SKIN, TABLE, simplified_mesh, world_bounds

#: the 1080p layout (pixels); ``--scale 2`` doubles every size for 4K
BASE = dict(W=1920, H=1080, BAR=132, GAP=12, STRIP_H=236)
STEP_S = 0.005                                 # Genesis time step (s)
SUBSTEPS = {30: 6, 60: 3}                      # steps per frame (the force servo was tuned at 6 / 30 fps)
SECONDS = 15.0
ORBIT = 6.5                                    # s: the camera's round trip ends at the filmed side
SPLIT = (6.5, 7.4)                             # s: the real video slides in
STRIP = (10.0, 10.7)                           # s: the US panels rise
LOOK = np.array([0.34, 0.22, 0.37])            # camera target (m, robot world)
#: camera (azimuth deg, horizontal distance m, height m) at the start, at the filmed side (end of
#: the orbit, one full turn later) and at the end (a slow drift)
CAM_START, CAM_SIDE, CAM_END = (256.0, 1.95, 1.05), (-104.0, 1.42, 0.38), (-95.0, 1.36, 0.36)
CAPTIONS = [(0.4, 6.3, "a recorded robot sweep, replayed in Genesis on the phantom built from its CBCT"),
            (6.8, 9.9, "the real robot collecting data, filmed from the same side"),
            (10.4, 14.6, "what the probe sees at the recorded pose: two simulators next to the real B-mode")]
PANEL_LABELS = ("CBCT on the US plane", "physics-based US", "learned US (CUT)", "real B-mode")


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def smoother(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * x * (x * (6 * x - 15) + 10)


def camera_at(t: float) -> tuple[np.ndarray, np.ndarray]:
    """One full turn, eased in and out, spiralling down to the filmed side; then a slow drift."""
    if t < ORBIT:
        u = smoother(t / ORBIT)
        az, d, h = (a + (b - a) * u for a, b in zip(CAM_START, CAM_SIDE))
    else:
        u = (t - ORBIT) / (SECONDS - ORBIT)
        az, d, h = (a + (b - a) * u for a, b in zip(CAM_SIDE, CAM_END))
    az = math.radians(az)
    return LOOK + np.array([d * math.cos(az), d * math.sin(az), h]), LOOK


def project(points: np.ndarray, pos, lookat, fov_deg: float, res: tuple[int, int]) -> np.ndarray:
    """Pixel coordinates of world points for a pinhole camera at ``pos`` looking at ``lookat``
    (z up, vertical field of view), as Genesis' rasteriser renders it."""
    w, h = res
    back = np.asarray(pos, float) - np.asarray(lookat, float)
    back /= np.linalg.norm(back)
    right = np.cross([0.0, 0.0, 1.0], back)
    right /= np.linalg.norm(right)
    up = np.cross(back, right)
    d = np.asarray(points, float) - np.asarray(pos, float)
    x, y, z = d @ right, d @ up, -(d @ back)
    f = (h / 2) / math.tan(math.radians(fov_deg) / 2)
    return np.c_[w / 2 + f * x / z, h / 2 - f * y / z]


def homography(src: np.ndarray, dst: np.ndarray) -> list[float]:
    """PIL PERSPECTIVE coefficients mapping output pixels ``src`` to input pixels ``dst``."""
    A, b = [], []
    for (x, y), (u, v) in zip(src, dst):
        A += [[x, y, 1, 0, 0, 0, -u * x, -u * y], [0, 0, 0, x, y, 1, -v * x, -v * y]]
        b += [u, v]
    return np.linalg.solve(np.array(A, float), np.array(b, float)).tolist()


def stretch(img, support, hi=99.5):
    return np.clip(img / max(np.percentile(img[support], hi), 1e-6), 0, 1) * support


def window(img, support, lo=2.0, hi=99.5):
    a, b = np.percentile(img[support], [lo, hi])
    return np.clip((img - a) / max(b - a, 1e-6), 0, 1) * support


def crop_to(img: Image.Image, aspect: float) -> Image.Image:
    """The centred crop of ``img`` with width / height = ``aspect``."""
    w, h = img.size
    if w / h > aspect:
        cw = round(h * aspect)
        return img.crop(((w - cw) // 2, 0, (w - cw) // 2 + cw, h))
    ch = round(w / aspect)
    return img.crop((0, (h - ch) // 2, w, (h - ch) // 2 + ch))


class Sweep:
    """A recorded sweep: registered probe poses (CBCT mm) and their times, interpolated."""

    def __init__(self, name: str, lc2_dir: Path, sequences: Path):
        self.seq = load_sequence(sequences / f"{name}.npz")
        reg = load_registration(lc2_path(lc2_dir, name))
        idx = self.seq.contact_indices
        self.frames = idx
        self.poses = refined_sweep_poses(self.seq, reg["correction"])[idx]
        stamps = np.asarray(self.seq.extra["stamps"], float)[idx]
        self.t = stamps - stamps[0]
        self._slerp = Slerp(self.t, Rotation.from_matrix(self.poses[:, :3, :3]))

    def frame_at(self, t: float) -> int:
        """Index (into the contact frames) of the last frame recorded at or before ``t``."""
        return int(np.clip(np.searchsorted(self.t, t, side="right") - 1, 0, len(self.t) - 1))

    def world_pose(self, t: float) -> np.ndarray:
        t = float(np.clip(t, self.t[0], self.t[-1]))
        T = np.eye(4)
        T[:3, :3] = self._slerp([t]).as_matrix()[0]
        T[:3, 3] = [np.interp(t, self.t, self.poses[:, i, 3]) for i in range(3)]
        return T_WORLD_FROM_CBCT @ mm_to_meters(T)


def real_video_frames(path: Path, size: tuple[int, int]) -> tuple[list[np.ndarray], float]:
    """Every frame of the video, resized (the audio and metadata are not read)."""
    import imageio_ffmpeg

    reader = imageio_ffmpeg.read_frames(str(path))
    meta = next(reader)
    w, h = meta["size"]
    frames = [np.asarray(Image.frombytes("RGB", (w, h), raw).resize(size, Image.LANCZOS)) for raw in reader]
    return frames, float(meta["fps"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sequence", default="scan11")
    ap.add_argument("--mesh", type=Path, required=True, help="phantom surface STL (CBCT mm)")
    ap.add_argument("--real-video", type=Path, required=True, help="video of the real robot (portrait)")
    ap.add_argument("--cut", type=Path, default=None, help="CUT generator.pt: adds the learned-US panel")
    ap.add_argument("--force-n", type=float, default=5.0, help="contact force to hold (N)")
    ap.add_argument("--fov", type=float, default=34.0)
    ap.add_argument("--supersample", type=float, default=1.5)
    ap.add_argument("--scale", type=int, default=1, choices=(1, 2), help="1: 1920 x 1080, 2: 3840 x 2160")
    ap.add_argument("--fps", type=int, default=30, choices=(30, 60),
                    help="60 shows every real-video frame twice and renders the simulation 3 steps apart")
    ap.add_argument("--crf", type=int, default=19, help="H.264 quality (lower is better)")
    ap.add_argument("--faces", type=int, default=150_000, help="decimate the body surface to this")
    ap.add_argument("--backend", choices=("cpu", "gpu"), default="cpu", help="Genesis physics backend")
    ap.add_argument("--preview", type=float, nargs="+", default=None, metavar="T",
                    help="render only the frames at these times (s), as a sheet")
    ap.add_argument("--volume", type=Path, default=CBCT)
    ap.add_argument("--sequences", type=Path, default=SEQUENCES)
    ap.add_argument("--lc2-dir", type=Path, default=LC2_DIR)
    ap.add_argument("--fan", type=Path, default=FAN)
    ap.add_argument("--gif-width", type=int, default=600)
    ap.add_argument("--gif-fps", type=float, default=10.0)
    ap.add_argument("--out", type=Path, default=Path("docs/assets/trailer"))
    args = ap.parse_args()
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    import imageio_ffmpeg
    from matplotlib import font_manager

    from deepussim.sim import SceneConfig, UltrasoundScene

    # ---- layout --------------------------------------------------------------------------------
    S, FPS = args.scale, args.fps
    W, H, BAR, GAP, STRIP_H = (v * S for v in BASE.values())
    PH = H - 2 * BAR                                       # picture height between the bars
    substeps = SUBSTEPS[FPS]
    reader = imageio_ffmpeg.read_frames(str(args.real_video))
    real_size = next(reader)["size"]
    reader.close()
    right_w = round(PH * real_size[0] / real_size[1])     # the real video at full picture height
    left_w = W - right_w - GAP
    ss = args.supersample
    res = (int(W * ss), int(PH * ss))                     # the simulation is rendered full-frame

    # ---- data ----------------------------------------------------------------------------------
    sweep = Sweep(args.sequence, args.lc2_dir, args.sequences)
    if sweep.t[-1] < SECONDS:
        raise SystemExit(f"{args.sequence} lasts {sweep.t[-1]:.1f} s; the trailer needs {SECONDS:.0f} s")
    volume, fan = load_volume(args.volume), UsFan.load(args.fan)
    support = fan.support_mask()
    rows, cols = np.flatnonzero(support.any(1)), np.flatnonzero(support.any(0))
    r0, c0 = max(rows[0] - 3, 0), max(cols[0] - 3, 0)
    r1, c1 = min(rows[-1] + 4, support.shape[0]), min(cols[-1] + 4, support.shape[1])
    box = (slice(r0, r1), slice(c0, c1))
    grid = fan.pixel_grid_probe_mm().reshape(4, *fan.shape)               # probe-frame mm per pixel
    corners_probe = np.stack([grid[:, r, c] for r, c in ((r0, c0), (r0, c1 - 1), (r1 - 1, c1 - 1), (r1 - 1, c0))])
    corners_probe[:, :3] /= 1000.0
    times = args.preview if args.preview is not None else np.arange(0, SECONDS, 1 / FPS)
    used = sorted({sweep.frame_at(t) for t in times})
    strip_used = {sweep.frame_at(t) for t in times if t >= STRIP[0]}
    n_panels = 4 if args.cut else 3
    aspect = (c1 - c0) / (r1 - r0)
    panel_h = STRIP_H - 30 * S
    panel_w = round(panel_h * aspect)
    fit = (left_w - 48 * S - (n_panels - 1) * 2 * GAP) // n_panels          # keep the strip inside the column
    if panel_w > fit:
        panel_w, panel_h = fit, round(fit / aspect)
    cut = None
    if args.cut:
        from deepussim.render.neural import NeuralRenderer

        cut = NeuralRenderer(args.cut, "cpu")
    slices, panels = {}, {}
    for k in used:
        sector = cbct_on_us_grid(volume, sweep.poses[k], fan)
        ct = window(sector, support)
        slices[k] = ct[box]
        if k not in strip_used:
            continue
        images = [ct, stretch(render_display(sector, support=support), support)]
        if cut is not None:
            images.append(stretch(cut(sector), support))
        images.append(stretch(sweep.seq.images[sweep.frames[k]] / 255.0, support))
        panels[k] = [Image.fromarray((img[box] * 255).astype(np.uint8)).resize((panel_w, panel_h), Image.LANCZOS)
                     .convert("RGB") for img in images]
    labels = PANEL_LABELS if cut is not None else tuple(x for x in PANEL_LABELS if "CUT" not in x)
    print(f"{len(used)} recorded frames resliced, {len(panels)} rendered for the panels", flush=True)

    # ---- the US plane in the scene: the CBCT where it cuts the body, a thin light outline --------
    sup = support[box]
    edge = binary_dilation(sup, iterations=2) & ~sup

    def overlay(img: Image.Image, k: int, T_probe: np.ndarray, pos, lookat) -> Image.Image:
        world = (T_probe @ corners_probe.T).T[:, :3]
        px = project(world, pos, lookat, args.fov, img.size)
        hh, ww = sup.shape
        coeffs = homography(px, np.array([[0, 0], [ww - 1, 0], [ww - 1, hh - 1], [0, hh - 1]], float))
        rgb = np.repeat((255 * slices[k] ** 1.2)[..., None], 3, axis=2)
        rgb[edge] = 235
        alpha = np.where(edge, 0.9, sup * 0.82)
        warp = Image.fromarray(rgb.astype(np.uint8)).transform(img.size, Image.PERSPECTIVE, coeffs, Image.BILINEAR)
        a = Image.fromarray((alpha * 255).astype(np.uint8)).transform(img.size, Image.PERSPECTIVE, coeffs,
                                                                       Image.BILINEAR)
        al = np.asarray(a, float)[..., None] / 255
        out = np.asarray(img, float) * (1 - al) + np.asarray(warp, float) * al
        return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))

    # ---- the scene -----------------------------------------------------------------------------
    mesh = simplified_mesh(args.mesh, args.faces, args.out.parent / ".cache")
    lo, hi = world_bounds(mesh)
    T = T_WORLD_FROM_CBCT

    def table(gs, scene):
        size = (hi[0] - lo[0] + 0.12, hi[1] - lo[1] + 0.12, max(lo[2], 0.02))
        scene.add_entity(gs.morphs.Box(size=size, pos=((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, size[2] / 2),
                                       fixed=True, collision=False), surface=gs.surfaces.Default(color=TABLE))

    pos0, look0 = camera_at(0.0)
    scene = UltrasoundScene(SceneConfig(
        backend=args.backend, dt=STEP_S, phantom_mesh=str(mesh), phantom_pos=tuple(T[:3, 3]),
        phantom_quat=tuple(mat_to_quat(T[:3, :3])), phantom_color=SKIN, extras=[table],
        camera=dict(res=res, pos=tuple(pos0), lookat=tuple(look0), fov=args.fov),
        vis=dict(show_world_frame=False, shadow=True, background_color=(0.03, 0.04, 0.06),
                 ambient_light=(0.22, 0.22, 0.24)))).build()
    scene.reset()

    first = sweep.world_pose(0.0)
    axial0 = first[:3, 2] / np.linalg.norm(first[:3, 2])
    scene.servo_to_force(first, target_n=args.force_n)
    depth = float((scene.probe_pose()[:3, 3] - first[:3, 3]) @ axial0)
    f_filt = args.force_n
    trail: list[np.ndarray] = []

    def follow(t: float) -> None:
        """Track the sweep for one frame (``substeps`` x 5 ms of simulation), the press depth servoed
        on the low-passed contact force; record the probe's path."""
        nonlocal depth, f_filt
        target = sweep.world_pose(t)
        axial = target[:3, 2] / np.linalg.norm(target[:3, 2])
        for _ in range(substeps):
            cmd = target.copy()
            cmd[:3, 3] += depth * axial
            scene.set_probe_pose(cmd)
            scene.step(1)
            f_filt = 0.6 * f_filt + 0.4 * float(np.linalg.norm(scene.contact_force()))
            depth = float(np.clip(depth + np.clip(8e-5 * (args.force_n - f_filt), -1e-3, 1e-3), -0.03, 0.03))
        trail.append(scene.probe_pose()[:3, 3].copy())

    def sim_frame(t: float) -> Image.Image:
        """The full-frame render at ``t`` with the US plane and the probe's path on the skin."""
        pos, lookat = camera_at(t)
        scene.set_camera(pos, lookat)
        img = overlay(Image.fromarray(scene.render()), sweep.frame_at(t), scene.probe_pose(), pos, lookat)
        if len(trail) > 1:
            pts = project(np.array(trail), pos, lookat, args.fov, img.size)
            layer = Image.new("L", img.size)
            ImageDraw.Draw(layer).line([tuple(q) for q in pts], fill=255, width=max(2, int(2.5 * ss * S)))
            al = np.asarray(layer, float)[..., None] / 255 * 0.55
            img = Image.fromarray((np.asarray(img, float) * (1 - al) + 240 * al).astype(np.uint8))
        return img

    # ---- compositing ---------------------------------------------------------------------------
    font_path = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans"))
    bold_path = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans", weight="bold"))
    fonts = {"title": ImageFont.truetype(bold_path, 28 * S), "small": ImageFont.truetype(font_path, 19 * S),
             "caption": ImageFont.truetype(font_path, 24 * S), "label": ImageFont.truetype(font_path, 17 * S)}
    real, real_fps = real_video_frames(args.real_video, (right_w, PH))
    real_len = len(real) / real_fps
    MUTED = (140, 146, 158)

    def real_at(t: float) -> np.ndarray:
        """The real clip from SPLIT[0] on, looping with a short dissolve."""
        tv = max(0.0, t - SPLIT[0]) % real_len
        frame = real[min(len(real) - 1, int(tv * real_fps))].astype(float)
        if tv > real_len - 0.25:
            w = smooth((tv - (real_len - 0.25)) / 0.25)
            frame = (1 - w) * frame + w * real[min(len(real) - 1, int((tv - (real_len - 0.25)) * real_fps))]
        return frame.astype(np.uint8)

    def compose(t: float, sim: Image.Image, k: int) -> np.ndarray:
        split, strip = float(smoother((t - SPLIT[0]) / (SPLIT[1] - SPLIT[0]))), float(
            smoother((t - STRIP[0]) / (STRIP[1] - STRIP[0])))
        pic = Image.new("RGB", (W, PH), (9, 11, 15))
        sim_w = round(W - split * (right_w + GAP))
        sim_vis = round(PH - strip * (STRIP_H + GAP))
        pic.paste(crop_to(sim, sim_w / sim_vis).resize((sim_w, sim_vis), Image.LANCZOS), (0, 0))
        if split > 0:
            pic.paste(Image.fromarray(real_at(t)), (round(W - split * right_w), 0))
        d = ImageDraw.Draw(pic)
        if strip > 0 and k in panels:
            x0 = (left_w - n_panels * panel_w - (n_panels - 1) * 2 * GAP) // 2
            y = sim_vis + GAP + round((1 - strip) * 40 * S)                       # rise as they fade in
            for i, (panel, label) in enumerate(zip(panels[k], labels)):
                px = x0 + i * (panel_w + 2 * GAP)
                region = pic.crop((px, y, px + panel_w, y + panel_h))
                pic.paste(Image.blend(region, panel, strip), (px, y))
                tw = d.textlength(label, font=fonts["label"])
                d.text((px + (panel_w - tw) / 2, y + panel_h + 6 * S), label, font=fonts["label"],
                       fill=tuple(int(c * strip) for c in (150, 156, 168)))
        canvas = Image.new("RGB", (W, H), (6, 7, 10))
        fade = float(min(1.0, t / 0.6, (SECONDS - t) / 0.6)) if args.preview is None else 1.0
        canvas.paste(Image.fromarray((np.asarray(pic, float) * max(fade, 0.0)).astype(np.uint8)), (0, BAR))
        d = ImageDraw.Draw(canvas)
        d.text((48 * S, (BAR - 32 * S) / 2), "DeepUS-Sim", font=fonts["title"], fill=(236, 238, 242))
        y_head = (BAR - 22 * S) / 2
        sim_label = "simulation  ·  Genesis + CBCT"
        x_sim, a_head = (W - 48 * S, 1 - 2 * split) if split < 0.5 else (left_w - 24 * S, 2 * split - 1)  # out, then in
        d.text((x_sim - d.textlength(sim_label, font=fonts["small"]), y_head), sim_label, font=fonts["small"],
               fill=tuple(int(c * a_head) for c in MUTED))
        if split >= 0.5:
            d.text((left_w + GAP + 24 * S, y_head), "real robot  ·  data collection", font=fonts["small"],
                   fill=tuple(int(c * a_head) for c in MUTED))
        for c0_, c1_, text in CAPTIONS:
            if c0_ <= t <= c1_ or (args.preview is not None and c0_ <= t <= c1_ + 0.5):
                a = 1.0 if args.preview is not None else float(min(1.0, (t - c0_) / 0.3, (c1_ - t) / 0.3))
                tw = d.textlength(text, font=fonts["caption"])
                d.text(((W - tw) / 2, H - BAR + (BAR - 28 * S) / 2), text, font=fonts["caption"],
                       fill=tuple(int(228 * a) for _ in range(3)))
        return np.asarray(canvas)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.preview is not None:
        sheet_frames, t = [], 0.0
        for target in sorted(args.preview):
            while t <= target + 1e-9:
                follow(t)
                t += 1 / FPS
            sheet_frames.append(Image.fromarray(compose(target, sim_frame(target), sweep.frame_at(target))))
        sheet = Image.new("RGB", (W, H // 2 * ((len(sheet_frames) + 1) // 2)))
        for j, im in enumerate(sheet_frames):
            sheet.paste(im.resize((W // 2, H // 2), Image.LANCZOS), (W // 2 * (j % 2), H // 2 * (j // 2)))
        sheet.save(args.out.with_suffix(".preview.png"))
        print(f"wrote {args.out.with_suffix('.preview.png')}")
        return

    proc = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo",
                             "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
                             "-crf", str(args.crf), "-preset", "slow", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                             str(args.out.with_suffix(".mp4"))], stdin=subprocess.PIPE)
    n = int(round(SECONDS * FPS))
    step, gif = max(1, round(FPS / args.gif_fps)), []
    gh = round(args.gif_width * PH / W)
    forces = []
    for i in range(n):
        t = i / FPS
        follow(t)
        forces.append(float(np.linalg.norm(scene.contact_force())))
        frame = compose(t, sim_frame(t), sweep.frame_at(t))
        proc.stdin.write(frame.tobytes())
        if i % step == 0 and 0.6 <= t <= SECONDS - 0.6:
            gif.append(Image.fromarray(frame[BAR:H - BAR]).resize((args.gif_width, gh), Image.LANCZOS))
        if i == int(12.0 * FPS):
            Image.fromarray(frame).save(args.out.with_suffix(".png"))
        if (i + 1) % 30 == 0:
            print(f"frame {i + 1}/{n}  |F| = {forces[-1]:.1f} N", flush=True)
    proc.stdin.close()
    if proc.wait():
        raise SystemExit("ffmpeg failed")
    pal = [g.quantize(colors=160, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for g in gif]
    pal[0].save(args.out.with_suffix(".gif"), save_all=True, append_images=pal[1:],
                duration=int(1000 / args.gif_fps), loop=0, optimize=True, disposal=1)
    f = np.array(forces)
    print(f"contact force: median {np.median(f):.1f} N, 90th percentile {np.percentile(f, 90):.1f} N, "
          f"frames without contact {np.mean(f < 0.5):.0%}")
    print(f"wrote {args.out}.mp4 / .gif / .png  ({n} frames, {SECONDS:.0f} s)")


if __name__ == "__main__":
    main()
