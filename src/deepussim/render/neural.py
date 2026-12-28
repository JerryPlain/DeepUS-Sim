"""Inference with a trained CUT generator: any ``[0, 1]`` source image -> US-like image.

The networks work on ``[-1, 1]``: black is -1 and white is +1 in every picture. Nothing is stretched picture by
picture, so the generator sees the grey levels that the reslicer and the scanner gave. The source is a CBCT cut
for the *CUT* renderer and a physics B-mode image for the *physics-refined* renderer.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def to_unit(x: np.ndarray) -> np.ndarray:
    """``[0, 1]`` -> ``[-1, 1]``; 8-bit pictures are divided by 255 first."""
    x = np.asarray(x)
    return x.astype(np.float32) / (127.5 if x.dtype == np.uint8 else 0.5) - 1.0


def from_unit(y: np.ndarray) -> np.ndarray:
    return np.clip((np.asarray(y, dtype=np.float32) + 1.0) * 0.5, 0.0, 1.0)


def load_generator(path, device: str = "cpu"):
    """Load ``G`` from a ``generator.pt`` written by ``scripts/train_renderer.py``."""
    import torch

    from .networks import ResnetGenerator

    ck = torch.load(Path(path), map_location=device, weights_only=False)
    args = ck.get("args") or {}
    G = ResnetGenerator(1, 1, int(args.get("ngf", 64)), int(args.get("n_blocks", 9)))
    G.load_state_dict(ck["G"])
    return G.eval().to(device), ck


class NeuralRenderer:
    """Callable ``image -> US image in [0, 1]`` backed by a trained generator."""

    def __init__(self, ckpt, device: str | None = None):
        import torch

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.G, ck = load_generator(ckpt, self.device)
        self.step = ck.get("step")

    def render_batch(self, images: np.ndarray, batch_size: int = 4, raw: bool = False,
                     log=None) -> np.ndarray:
        """Render a stack ``(N, H, W)``. ``raw=True`` returns the generator output in [-1, 1]."""
        import torch

        out = []
        with torch.no_grad():
            for s in range(0, len(images), batch_size):
                x = np.stack([to_unit(im) for im in images[s:s + batch_size]])
                y = self.G(torch.from_numpy(x)[:, None].to(self.device)).cpu().numpy()[:, 0]
                out.append(y)
                if log:
                    log(f"rendered {min(s + batch_size, len(images))}/{len(images)}")
        y = np.concatenate(out).astype(np.float32)
        return y if raw else from_unit(y)

    def __call__(self, image: np.ndarray) -> np.ndarray:
        return self.render_batch(np.asarray(image)[None])[0]
