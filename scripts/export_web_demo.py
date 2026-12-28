"""Export a reduced copy of the data for the interactive web demo (docs/index.html).

Writes ``docs/demo/data/``::

    meta.json       grid, US fan, tilt limits, recorded sweeps, label names
    ct.bin.gz       uint8 CBCT on isotropic voxels (default 1 mm), cropped to the phantom; 0..255 is the
                    one grey window of every cut (deepussim.reslice.grey)
    labels.bin.gz   uint8 label map holding only the kept organs (default: the liver)
    surface.bin     phantom surface: float32 xyz (CBCT mm) + uint32 triangle indices
    organs.bin.gz   the organs as meshes for the 3-D view: int16 positions, int8 normals, indices
    frames/*.jpg    a few real B-mode frames per sweep at half resolution

Only a reduced copy is exported, never the full dataset: coarser voxels, 8-bit intensity,
one organ label and a handful of frames.

    python scripts/export_web_demo.py              # from data/ (needs SimpleITK)
    python scripts/export_web_demo.py --standin    # a synthetic abdomen, no data needed

The demo samples the CBCT along the probe's fan in the browser and renders it with the same
physics model as ``deepussim.render.physics``.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import struct
from pathlib import Path

import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "docs" / "demo" / "data"
FAN = ROOT / "configs" / "us_fan.json"

# The tilt range of the generated views (scripts/generate_trajectories.py, TiltConfig):
# across the probe (about its x axis) and along it (about its y axis).
TILT_ACROSS_DEG = 24.0
TILT_ALONG_DEG = 12.0
PRESS_MM = 3.0                     # stand-in: how far the probe is pressed into the skin


# ----------------------------------------------------------------------------- writing
def write_volume(path: Path, data: np.ndarray) -> int:
    """uint8 ``(ni, nj, nk)`` volume, i fastest (index = i + ni * (j + nj * k)), gzipped."""
    raw = np.ascontiguousarray(np.transpose(data.astype(np.uint8), (2, 1, 0))).tobytes()
    path.write_bytes(gzip.compress(raw, compresslevel=9, mtime=0))
    return path.stat().st_size


def write_surface(path: Path, verts: np.ndarray, faces: np.ndarray) -> None:
    head = struct.pack("<II", len(verts), len(faces))
    path.write_bytes(head + verts.astype("<f4").tobytes() + faces.astype("<u4").tobytes())


def write_organs(path: Path, organs: dict[str, np.ndarray], affine: np.ndarray) -> list[dict]:
    """One mesh per organ mask, packed for ``unpackMesh`` in ``docs/demo/stage.js``."""
    chunks, out, at = [], [], 0

    def put(a: np.ndarray) -> int:
        nonlocal at
        b = a.tobytes()
        start = at
        chunks.append(b + bytes(-len(b) % 4))
        at += len(chunks[-1])
        return start

    for name, mask in organs.items():
        if not mask.any():
            continue
        v, f = mask_surface(mask, affine, step=2)
        n = np.zeros_like(v)
        tri = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
        for k in range(3):
            np.add.at(n, f[:, k], tri)
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        o = (v.min(0) + v.max(0)) / 2
        sc = float(np.abs(v - o).max())
        wide = 2 if len(v) < 65536 else 4
        out.append({"name": name, "n": len(v), "f": len(f), "o": o.round(4).tolist(), "s": round(sc, 5), "w": wide,
                    "p": put(np.round((v - o) / sc * 32767).astype("<i2")),
                    "k": put(np.round(n * 127).astype("i1")),
                    "i": put(f.astype("<u2" if wide == 2 else "<u4"))})
    path.write_bytes(gzip.compress(b"".join(chunks), compresslevel=9, mtime=0))
    return out


def flat(T: np.ndarray, nd: int = 3) -> list[float]:
    return [round(float(v), nd) for v in np.asarray(T, float).ravel()]


# ----------------------------------------------------------------------------- geometry
def resample_iso(data: np.ndarray, affine: np.ndarray, voxel_mm: float, order: int):
    """Resample onto ``voxel_mm`` voxels along the volume's own axes."""
    spacing = np.linalg.norm(affine[:3, :3], axis=0)
    f = voxel_mm / spacing                                     # old voxels per new voxel
    shape = np.maximum(1, np.floor((np.array(data.shape) - 1) / f).astype(int) + 1)
    out = ndimage.affine_transform(data.astype(np.float32), np.diag(f), output_shape=tuple(shape),
                                   order=order, mode="nearest")
    new_affine = affine @ np.diag([*f, 1.0])
    return out, new_affine


def body_mask(ct: np.ndarray) -> np.ndarray:
    from skimage.filters import threshold_otsu

    m = ct > threshold_otsu(ct)
    m = ndimage.binary_closing(m, iterations=2)
    lab, n = ndimage.label(m)
    if n > 1:
        sizes = ndimage.sum(m, lab, range(1, n + 1))
        m = lab == (1 + int(np.argmax(sizes)))
    return ndimage.binary_fill_holes(m)


def crop_box(mask: np.ndarray, margin: int) -> tuple[slice, ...]:
    idx = np.argwhere(mask)
    lo = np.maximum(idx.min(0) - margin, 0)
    hi = np.minimum(idx.max(0) + margin + 1, mask.shape)
    return tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))


def mask_surface(mask: np.ndarray, affine: np.ndarray, step: int = 3):
    """Closed surface of a voxel mask (marching cubes), in mm."""
    from skimage.measure import marching_cubes

    padded = np.pad(ndimage.gaussian_filter(mask.astype(np.float32), 1.0), 1)
    v, f, _, _ = marching_cubes(padded, 0.5, step_size=step)
    v = v - 1.0
    return v @ affine[:3, :3].T + affine[:3, 3], f[:, ::-1]


def read_stl(path: Path) -> tuple[np.ndarray, np.ndarray]:
    raw = path.read_bytes()
    n = struct.unpack("<I", raw[80:84])[0] if len(raw) >= 84 else 0
    if len(raw) == 84 + 50 * n:                                     # binary
        rec = np.frombuffer(raw[84:], dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)),
                                                     ("a", "<u2")]), count=n)
        tri = rec["v"].astype(np.float64)
    else:                                                           # ascii
        nums = [list(map(float, ln.split()[1:4])) for ln in raw.decode("ascii", "ignore").splitlines()
                if ln.strip().startswith("vertex")]
        tri = np.asarray(nums).reshape(-1, 3, 3)
    verts, inv = np.unique(tri.reshape(-1, 3).round(4), axis=0, return_inverse=True)
    return verts, inv.reshape(-1, 3)


def decimate(verts: np.ndarray, faces: np.ndarray, cell_mm: float):
    """Vertex clustering: merge vertices per ``cell_mm`` cell, drop collapsed triangles."""
    key = np.floor(verts / cell_mm).astype(np.int64)
    _, cid, counts = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    cid = cid.ravel()
    new_v = np.zeros((counts.size, 3))
    np.add.at(new_v, cid, verts)
    new_v /= counts[:, None]
    f = cid[faces]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    _, first = np.unique(np.sort(f, axis=1), axis=0, return_index=True)
    return new_v, f[np.sort(first)]


def frame(z: np.ndarray, x_hint: np.ndarray, origin: np.ndarray) -> np.ndarray:
    """Pose whose +z is ``z`` (into the body) and +x is as close to ``x_hint`` as possible."""
    z = z / np.linalg.norm(z)
    x = x_hint - z * (x_hint @ z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    T = np.eye(4)
    T[:3, :3] = np.column_stack([x, y, z])
    T[:3, 3] = origin
    return T


# ----------------------------------------------------------------------------- stand-in
def standin(voxel_mm: float):
    """A synthetic abdomen in DICOM-LPS mm, lying belly up (anterior = -y).

    Skin, fat and muscle layers, a liver with vessels, a gallbladder, a stomach with a gas
    pocket, both kidneys, the aorta and vena cava, the spine and two ribs: enough for the
    physics renderer to show interfaces, attenuation and acoustic shadows. The grey values lie where
    the measured echo (``deepussim.render.physics.ECHO_DB``) makes tissue what it is in the phantom:
    soft tissue bright, the liver darker, everything that holds fluid darkest.
    """
    rng = np.random.default_rng(7)
    xs = np.arange(-100, 100, voxel_mm)
    ys = np.arange(-80, 86, voxel_mm)
    zs = np.arange(-90, 90, voxel_mm)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    ct = np.zeros(X.shape, np.float32)

    a = 92.0 - 0.0015 * Z ** 2
    b = 68.0 - 0.0010 * Z ** 2
    cy = 10.0
    r = np.sqrt((X / a) ** 2 + ((Y - cy) / b) ** 2)
    body = r < 1.0
    depth = (1.0 - r) * np.sqrt(a * b)                       # ~distance under the skin (mm)

    tex = ndimage.gaussian_filter(rng.normal(0, 1, ct.shape).astype(np.float32), 2.0)
    tex /= tex.std() + 1e-6
    fine = ndimage.gaussian_filter(rng.normal(0, 1, ct.shape).astype(np.float32), 0.8)
    fine /= fine.std() + 1e-6

    ct[body] = 0.44 + 0.03 * tex[body]                      # bowel and soft tissue
    wall = body & (depth < 20) & (Y < cy + 20)
    ct[wall & (depth >= 12)] = 0.50                          # abdominal muscle
    ct[body & (depth < 12) & (depth >= 2)] = 0.37            # subcutaneous fat
    ct[body & (depth < 2)] = 0.55                            # skin

    def ell(c, s):
        return ((X - c[0]) / s[0]) ** 2 + ((Y - c[1]) / s[1]) ** 2 + ((Z - c[2]) / s[2]) ** 2 < 1

    def tube(p0, p1, rad):
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        d = p1 - p0
        t = np.clip(((X - p0[0]) * d[0] + (Y - p0[1]) * d[1] + (Z - p0[2]) * d[2]) / (d @ d), 0, 1)
        return ((X - p0[0] - t * d[0]) ** 2 + (Y - p0[1] - t * d[1]) ** 2
                + (Z - p0[2] - t * d[2]) ** 2) < rad ** 2

    inner = body & (depth >= 20)
    liver = ell((-38, 2, 30), (48, 42, 58)) & inner
    ct[liver] = 0.575 + 0.012 * fine[liver]
    for p0, p1, rad in [((-20, 10, 75), (-58, 0, 2), 4.5), ((-28, 16, 62), (-18, -14, -8), 3.2),
                        ((-24, 12, 8), (-52, 18, 48), 5.0), ((-45, -8, 55), (-62, 12, 20), 2.6)]:
        ct[tube(p0, p1, rad) & liver] = 0.14
    gall = ell((-12, -18, -8), (11, 9, 22)) & inner
    ct[gall] = 0.12
    stomach = ell((36, -4, 34), (30, 22, 30)) & inner
    ct[stomach] = 0.52 + 0.012 * fine[stomach]
    ct[stomach & (Y < -10)] = 0.02                           # gas pocket: total reflection
    kidneys = np.zeros_like(body)
    for c in [(-50, 42, -15), (52, 45, -10)]:
        k = ell(c, (16, 13, 30)) & inner
        kidneys |= k
        ct[k] = 0.56
        ct[ell(c, (8, 6, 18)) & k] = 0.44
    aorta = tube((14, 30, -90), (14, 30, 90), 10) & body
    cava = tube((-15, 32, -90), (-15, 32, 90), 11) & body
    spine = tube((0, 52, -90), (0, 52, 90), 15) & body
    ct[aorta] = 0.14
    ct[cava] = 0.14
    ct[spine] = 0.95                                         # vertebral bodies
    ct[tube((0, 70, -90), (0, 70, 90), 6) & body] = 0.30
    ribs = np.zeros_like(body)
    for zc in (52.0, 74.0):                                  # two ribs along the right side
        rib = body & (np.abs(Z - zc) < 4) & (depth > 13) & (depth < 19) & (X < -30) & (Y < 40)
        ribs |= rib
        ct[rib] = 0.92

    ct = ndimage.gaussian_filter(ct, 0.6)
    ct[~body] = 0.0
    labels = np.where(liver, 2, 0).astype(np.uint8)

    affine = np.diag([voxel_mm, voxel_mm, voxel_mm, 1.0])
    affine[:3, 3] = [xs[0], ys[0], zs[0]]
    u8 = np.clip(ct * 255.0, 0, 255).astype(np.uint8)

    # three sweeps over the liver: straight down, image plane transverse, slightly pressed in
    sweeps = []
    for k, x0 in enumerate((-48.0, -32.0, -16.0)):
        path = []
        for z0 in np.linspace(-15, 65, 41):
            aa, bb = 92.0 - 0.0015 * z0 ** 2, 68.0 - 0.0010 * z0 ** 2
            y0 = cy - bb * np.sqrt(max(0.0, 1 - (x0 / aa) ** 2)) + PRESS_MM
            path.append(flat(frame(np.array([0, 1.0, 0]), np.array([1.0, 0, 0]), np.array([x0, y0, z0]))))
        sweeps.append({"name": f"sweep {k + 1}", "path": path, "frames": []})
    verts, faces = mask_surface(body, affine)
    organs = {"liver": liver, "gallbladder": gall, "stomach": stomach, "kidneys": kidneys, "aorta": aorta,
              "vena cava": cava, "spine": spine, "ribs": ribs}
    return u8, labels, affine, {"2": "liver"}, sweeps, (verts, faces), organs


# ----------------------------------------------------------------------------- real data
def real(args):
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))
    sys.path.insert(0, str(ROOT / "src"))
    from PIL import Image

    from _common import CBCT, COLORTABLE, LABELS, sequence_paths
    from deepussim.calib import Rig
    from deepussim.data import load_sequence, load_volume
    from deepussim.reslice import grey

    vol = load_volume(CBCT)
    ct, affine = resample_iso(vol.data, vol.affine, args.voxel_mm, order=1)
    mask = body_mask(ct)
    box = crop_box(mask, margin=4)
    ct, mask = ct[box], mask[box]
    affine = affine @ np.vstack([np.column_stack([np.eye(3), [s.start for s in box]]), [0, 0, 0, 1]])
    u8 = np.round(grey(ct, vol.window) * 255.0).astype(np.uint8)
    u8[~ndimage.binary_dilation(mask, iterations=2)] = 0

    names = {}
    with open(COLORTABLE, newline="") as fh:
        for row in csv.reader(fh):
            if row and row[0].strip().isdigit():
                names[int(row[0])] = row[1].strip().lower()
    keep = [i for i, n in names.items() if n in args.keep_labels]
    lab_vol = load_volume(LABELS, dtype=None)
    lab, _ = resample_iso(lab_vol.data, lab_vol.affine, args.voxel_mm, order=0)
    lab = np.rint(lab[box]).astype(np.int32)
    labels = np.where(np.isin(lab, keep), lab, 0).astype(np.uint8)
    label_names = {str(i): names[i] for i in keep}

    mesh = DATA / "cbct" / "phantom_surface.stl"
    if mesh.exists():
        verts, faces = decimate(*read_stl(mesh), cell_mm=args.mesh_cell_mm)
    else:
        verts, faces = mask_surface(mask, affine)

    frames_dir = args.out / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    sweeps, rig = [], Rig()
    for path in sequence_paths():
        seq = load_sequence(path, rig.image_delay_s)
        contact, poses = seq.contact_indices, rig.poses_cbct(seq.poses, path.stem)

        def evenly(n, contact=contact):
            return np.unique(contact[np.linspace(0, len(contact) - 1, min(n, len(contact))).round().astype(int)])

        frames = []
        for i in evenly(args.frames_per_sweep):
            img = Image.fromarray(seq.images[i]).convert("L")
            img = img.resize((img.width // 2, img.height // 2), Image.LANCZOS)
            name = f"{path.stem}_{seq.recorded_index[i]:05d}.jpg"
            img.save(frames_dir / name, quality=80, optimize=True)
            frames.append({"pose": flat(poses[i]), "image": f"frames/{name}"})
        path_poses = [flat(poses[i]) for i in evenly(args.path_poses)]
        sweeps.append({"name": path.stem, "path": path_poses, "frames": frames})
        print(f"{path.stem}: {len(path_poses)} path poses, {len(frames)} frames")
    organs = {names[i]: labels == i for i in keep}
    return u8, labels, affine, label_names, sweeps, (verts, faces), organs


# ----------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--standin", action="store_true", help="synthetic abdomen instead of data/")
    ap.add_argument("--voxel-mm", type=float, default=1.0, help="isotropic voxel size (>= 1 mm)")
    ap.add_argument("--keep-labels", nargs="+", default=["liver"], help="organ names to keep")
    ap.add_argument("--frames-per-sweep", type=int, default=3)
    ap.add_argument("--path-poses", type=int, default=60, help="poses per sweep path")
    ap.add_argument("--mesh-cell-mm", type=float, default=2.0, help="surface decimation cell")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    if args.voxel_mm < 1.0:
        ap.error("--voxel-mm below 1 mm would export close to the full-resolution CBCT")
    args.out.mkdir(parents=True, exist_ok=True)

    if args.standin:
        u8, labels, affine, label_names, sweeps, (verts, faces), organs = standin(args.voxel_mm)
    else:
        u8, labels, affine, label_names, sweeps, (verts, faces), organs = real(args)

    poses = [np.asarray(p, float).reshape(4, 4) for s in sweeps for p in s["path"]]
    down = np.mean([p[:3, 2] for p in poses], axis=0)
    lateral = np.mean([p[:3, 0] for p in poses], axis=0)

    n_ct = write_volume(args.out / "ct.bin.gz", u8)
    n_lab = write_volume(args.out / "labels.bin.gz", labels)
    write_surface(args.out / "surface.bin", verts, faces)
    organ_meshes = write_organs(args.out / "organs.bin.gz", organs, affine)
    meta = {
        "standin": bool(args.standin),
        "volume": {"shape": list(u8.shape), "affine": flat(affine, 4), "ct": "ct.bin.gz",
                   "labels": "labels.bin.gz", "label_names": label_names},
        "surface": "surface.bin",
        "organs": {"file": "organs.bin.gz", "meshes": organ_meshes},
        "fan": json.loads(FAN.read_text()),
        "tilt_deg": {"across": TILT_ACROSS_DEG, "along": TILT_ALONG_DEG},
        "down": flat(down / np.linalg.norm(down), 4),
        "lateral": flat(lateral / np.linalg.norm(lateral), 4),
        "sweeps": sweeps,
    }
    (args.out / "meta.json").write_text(json.dumps(meta, separators=(",", ":")))
    print(f"ct {u8.shape} at {args.voxel_mm} mm: {n_ct / 1e6:.2f} MB, labels {n_lab / 1e3:.0f} kB, "
          f"surface {len(verts)} verts / {len(faces)} tris, {len(sweeps)} sweeps -> {args.out}")


if __name__ == "__main__":
    main()
