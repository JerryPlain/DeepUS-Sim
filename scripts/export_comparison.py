#!/usr/bin/env python
"""Export the comparison of the demo page: every held-out sweep as the scanner saw it and as each renderer draws it.

    python scripts/eval_renderer.py --ckpt ...            # first: the score of every frame
    python scripts/export_comparison.py --ckpt "CUT=runs/cut/generator.pt" \\
        --ckpt "CUT, old calibration=runs/cut_superseded/generator.pt@data/pairs/superseded" \\
        --ckpt "physics-refined=runs/physics_refined/generator.pt@data/pairs/physics"

Writes ``docs/demo/data/compare/``::

    <sweep>.mp4     evenly spaced frames of the sweep, nothing picked. All pictures of a frame are tiles of ONE video
                    frame, which keeps them in step: the real image, the CBCT cut and one tile per renderer
    compare.json    where the tiles lie, the outline of the fan, and the anatomy score of every exported frame

Every tile has one brightness for the whole sweep (the 99.5th percentile becomes white), for display only.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from _common import FIGURES, PAIRS, ROOT, TEST_SEQUENCES
from deepussim.calib import load_default_fan
from deepussim.eval.anatomy import nearest_views
from deepussim.viz.display import crop_box
from eval_renderer import NEAREST, load_renderers

REAL, CBCT = "real", "CBCT"
SHOWN = ("physics, measured echo", "CUT", "physics-refined", "CUT, old calibration", NEAREST)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", action="append", default=[], metavar="NAME=PATH[@PAIRS]", help="as for eval_renderer.py")
    ap.add_argument("--pairs", type=Path, default=PAIRS / "cbct")
    ap.add_argument("--scores", type=Path, default=FIGURES / "renderer_eval", help="the output folder of eval_renderer.py")
    ap.add_argument("--sweeps", nargs="+", default=list(TEST_SEQUENCES))
    ap.add_argument("--frames", type=int, default=64, help="at most so many frames per sweep")
    ap.add_argument("--tile", type=int, default=608, help="width of one picture (pixels)")
    ap.add_argument("--columns", type=int, default=4)
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--crf", type=int, default=30)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "demo" / "data" / "compare")
    args = ap.parse_args()

    import imageio_ffmpeg
    from PIL import Image

    fan = load_default_fan()
    support = fan.support_mask()
    rows, cols = crop_box(support, 3)
    cols = slice(cols.start, min(cols.stop, support.shape[1]))
    scale = args.tile / (cols.stop - cols.start)
    size = (args.tile, 2 * round((rows.stop - rows.start) * scale / 2))

    index = np.load(args.pairs / "index.npz")
    scores = np.load(args.scores / "renderer_eval.npz")
    table = json.loads((args.scores / "renderer_eval.json").read_text())["renderers"]
    real, cuts = (np.load(args.pairs / f, mmap_mode="r") for f in ("us.npy", "source.npy"))
    held = np.flatnonzero(np.isin(index["sweep"], args.sweeps))
    train = np.flatnonzero(~np.isin(index["sweep"], TEST_SEQUENCES))
    near, _ = nearest_views(index["poses"][held], index["poses"][train], fan)
    pool = ThreadPoolExecutor(args.jobs)
    made = load_renderers(args.ckpt, args.pairs, dict(zip(held.tolist(), train[near].tolist())), pool, device=args.device)
    names = [REAL, CBCT, *(n for n in SHOWN if n in made)]
    draw = {**made, REAL: lambda at: np.stack([real[i] for i in at]) / 255.0, CBCT: lambda at: np.stack([cuts[i] for i in at]) / 255.0}

    args.out.mkdir(parents=True, exist_ok=True)
    grid = (size[0] * args.columns, size[1] * -(-len(names) // args.columns))
    info = {"tile": size, "columns": args.columns, "fps": args.fps, "names": names, "sweeps": {},
            "fan": {"apex": [(fan.apex_x_px - cols.start) * scale, (fan.apex_y_px - rows.start) * scale],
                    "radii": [fan.r0_px * scale, fan.r1_px * scale], "opening_deg": fan.fov_deg},
            "all": {n: float(np.mean(list(table[n]["anatomy"]["own"].values()))) for n in names if n in table}}
    for sweep in args.sweeps:
        at = np.flatnonzero(index["sweep"] == sweep)
        at = at[np.linspace(0, len(at) - 1, min(args.frames, len(at))).round().astype(int)]
        mosaic = np.zeros((len(at), grid[1], grid[0]), np.uint8)
        for k, name in enumerate(names):
            pictures = np.asarray(draw[name](at), np.float32) * support
            if name != CBCT:
                pictures = pictures / max(np.percentile(pictures[:, support], 99.5), 1e-6)
            x, y = k % args.columns * size[0], k // args.columns * size[1]
            for i, picture in enumerate(pictures):
                small = Image.fromarray((np.clip(picture[rows, cols], 0, 1) * 255).astype(np.uint8)).resize(size, Image.LANCZOS)
                mosaic[i, y:y + size[1], x:x + size[0]] = np.asarray(small)
        path = args.out / f"{sweep}.mp4"
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "gray",
                        "-s", f"{grid[0]}x{grid[1]}", "-r", str(args.fps), "-i", "-", "-c:v", "libx264", "-preset", "slow",
                        "-crf", str(args.crf), "-g", "8", "-bf", "0", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)],
                       input=mosaic.tobytes(), check=True)
        here = {f: i for i, f in enumerate(scores["frame"].tolist()) if scores["sweep"][i] == sweep}
        rank = [here[f] for f in index["frame"][at].tolist()]
        info["sweeps"][sweep] = {
            "frames": index["frame"][at].tolist(), "of": int((index["sweep"] == sweep).sum()),
            "mean": {n: float(table[n]["anatomy"]["own"][sweep]) for n in names if n in table},
            "score": {n: np.round(scores[f"{n}|own"][rank].astype(float), 3).tolist() for n in names if f"{n}|own" in scores}}
        print(f"{sweep}: {len(at)} of {info['sweeps'][sweep]['of']} frames, {path.stat().st_size / 1e6:.1f} MB", flush=True)
    (args.out / "compare.json").write_text(json.dumps(info, separators=(",", ":")) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
