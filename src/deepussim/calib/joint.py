"""Joint calibration: one rig for all sweeps, found from the images themselves.

Which CBCT plane does a picture show? Three things decide it, and a ruler does not settle them:

* **mount** -- how the probe sits on the hand frame that the robot records: a turn about the beam,
  two tilts and a shift;
* **phantom** -- a small correction of the measured phantom pose;
* **delay** -- a picture is stamped when the computer *receives* it, not when the probe took it.

They stay the same for a whole session, so one set of 13 numbers has to explain every sweep.

**Score.** Vessels, the gallbladder or the stomach stand out from the tissue around them in the CBCT, and
they are dark in ultrasound. The score of a sweep is the correlation of the two: how much darker an echo is
than its surroundings, and how much the CBCT stands out at the place the guess assigns to it. The score of a
guess is the mean over the sweeps.

**Search.** Cross-entropy: draw guesses around the best ones so far, keep the best, narrow the spread. It
is started from *every* turn about the beam, because a turned or mirrored picture still looks like
ultrasound: nothing but the anatomy can tell.

Needs PyTorch; a GPU finishes in minutes. ``scripts/calibrate_rig.py`` runs it.
"""
from __future__ import annotations

from collections.abc import Sequence as Seq

import numpy as np
import torch
from scipy.ndimage import binary_erosion, gaussian_filter
from scipy.spatial.transform import Rotation

from ..data.sequence import Sequence
from ..data.volume import Volume
from ..geometry import make_transform, rot_x, rot_y, rot_z, translation
from .fan import UsFan, unwrap_fan

#: the unknowns: degrees, millimetres (mount: in the hand frame; phantom: robot base, about its middle), seconds
NAMES = ("tilt_x", "tilt_y", "turn", "x", "y", "z",
         "phantom_rx", "phantom_ry", "phantom_rz", "phantom_x", "phantom_y", "phantom_z", "delay")
#: how far the first guesses spread, and how far a guess may go from the start
SPREAD = (4.0, 4.0, 8.0, 10.0, 10.0, 6.0, 3.0, 3.0, 4.0, 12.0, 12.0, 6.0, 0.25)
LIMIT = (15.0, 15.0, 360.0, 40.0, 40.0, 30.0, 10.0, 10.0, 15.0, 45.0, 45.0, 30.0, 0.8)


# --------------------------------------------------------------------------- the 13 numbers as transforms
def _rotation(deg) -> np.ndarray:
    x, y, z = np.deg2rad(np.asarray(deg, float))
    return rot_z(z) @ rot_y(y) @ rot_x(x)


def ee_from_probe(p) -> np.ndarray:
    """``T_ee_from_probe`` (m) of a guess: ee is the recorded hand frame."""
    return make_transform(_rotation(p[:3]), np.asarray(p[3:6], float) / 1000.0)


def world_from_cbct(p, measured: np.ndarray, middle_m) -> np.ndarray:
    """The measured phantom pose (m), turned about the phantom's ``middle_m`` and shifted."""
    c = np.asarray(middle_m, float)
    fix = translation(c + np.asarray(p[9:12], float) / 1000.0) @ make_transform(_rotation(p[6:9]), np.zeros(3))
    return fix @ translation(-c) @ measured


def numbers_from(T_ee_from_probe, T_world_from_cbct, delay_s: float, measured: np.ndarray, middle_m) -> np.ndarray:
    """A given rig as 13 numbers: the inverse of :func:`ee_from_probe` and :func:`world_from_cbct`."""
    E, c = np.asarray(T_ee_from_probe, float), np.asarray(middle_m, float)
    fix = np.asarray(T_world_from_cbct, float) @ np.linalg.inv(measured)
    turn, turn_phantom = (Rotation.from_matrix(T[:3, :3]).as_euler("xyz", degrees=True) for T in (E, fix))
    return np.r_[turn, E[:3, 3] * 1000.0, turn_phantom, ((fix @ np.r_[c, 1.0])[:3] - c) * 1000.0, delay_s]


# --------------------------------------------------------------------------- what the two modalities show
def cbct_structure(volume: Volume, radius_mm: float = 11.0, band: tuple[float, float] = (0.72, 1.35),
                   top: float = 0.11) -> tuple[np.ndarray, np.ndarray]:
    """How much every soft-tissue voxel stands out from the tissue around it, and where soft tissue is.

    ``band`` (relative to the typical tissue value) keeps air and bone out, ``radius_mm`` is wider than a vessel.
    """
    v = volume.data.astype(np.float32) / volume.typical_tissue
    tissue = binary_erosion((v > band[0]) & (v < band[1]), iterations=2)
    m = tissue.astype(np.float32)

    def mean(sigma):
        return gaussian_filter(v * m, sigma) / np.maximum(gaussian_filter(m, sigma), 1e-3)

    around = mean(radius_mm / np.linalg.norm(volume.affine[:3, :3], axis=0))
    return np.where(tissue, np.minimum(np.abs(mean(1.0) - around), top), 0.0).astype(np.float32), tissue


def echo_darkness(images: np.ndarray, fan: UsFan, n_ax: int = 60, n_lat: int = 44) -> tuple[np.ndarray, np.ndarray]:
    """How much darker every echo is than its surroundings (log scale), on a coarse polar grid.

    Returns ``(darkness, use)``, both ``(frames, n_ax, n_lat)``. ``use`` leaves out scan lines without contact
    (nothing comes back near the face) and the first and last few millimetres.
    """
    fine = np.stack([gaussian_filter(unwrap_fan(im, fan, 4 * n_ax, 4 * n_lat), 3)[2::4, 2::4] for im in images])
    near = fine[:, 4:16].mean(1)
    use = np.repeat((near > 0.35 * np.median(near))[:, None], n_ax, 1).astype(np.float32)
    use[:, :5] = use[:, -3:] = 0.0
    log = np.log(fine + 4.0)
    size = (0, 8, 6)
    around = gaussian_filter(log * use, size) / np.maximum(gaussian_filter(use, size), 1e-3)
    return (np.clip(around - log, -1.0, 1.2) * use).astype(np.float32), use > 0


# --------------------------------------------------------------------------- the score
class JointCalibration:
    """The sweeps, the CBCT and the score of a guess. ``sweeps`` hold the *recorded* poses (``delay_s=0``)."""

    def __init__(self, volume: Volume, sweeps: Seq[Sequence], fan: UsFan, measured: np.ndarray,
                 frames_per_sweep: int = 48, n_ax: int = 60, n_lat: int = 44, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.names = [s.name for s in sweeps]
        self.measured = np.asarray(measured, float)
        middle = volume.affine @ np.r_[(np.array(volume.shape) - 1) / 2.0, 1.0]
        self.middle_m = (self.measured @ np.r_[middle[:3] / 1000.0, 1.0])[:3]

        stood, tissue = cbct_structure(volume)
        self._volume = self._t(np.stack([stood / stood.max(), tissue]))[None]
        self._size = self._t(np.array(volume.shape) - 1.0)
        self._voxel_from_mm = self._t(np.linalg.inv(volume.affine))
        self._mm_from_base = self._t(np.linalg.inv(self.measured))
        self._grid = self._t(fan.to_probe_geometry(n_ax=n_ax, n_lat=n_lat).plane_grid()[:3])

        t, pos, rot, when, sweep, dark, use = [], [], [], [], [], [], []
        for k, s in enumerate(sweeps):
            stamps = np.asarray(s.extra["stamps"], float)
            stamps = stamps - stamps[0] + 1e4 * k                       # one time axis, the sweeps far apart
            idx = s.contact_indices
            idx = idx[np.linspace(0, len(idx) - 1, min(frames_per_sweep, len(idx)), dtype=int)]
            d, u = echo_darkness(s.images[idx], fan, n_ax, n_lat)
            t.append(stamps)
            pos.append(s.poses[:, :3, 3] * 1000.0)
            rot.append(s.poses[:, :3, :3])
            when.append(stamps[idx])
            sweep += [k] * len(idx)
            dark.append(d.reshape(len(idx), -1))
            use.append(u.reshape(len(idx), -1))
        self._t_arm = torch.as_tensor(np.concatenate(t), dtype=torch.float64, device=self.device)
        self._when = torch.as_tensor(np.concatenate(when), dtype=torch.float64, device=self.device)
        self._pos, self._quat = self._t(np.concatenate(pos)), self._t(_continuous_quaternions(np.concatenate(rot)))
        self._sweep = torch.as_tensor(sweep, device=self.device)
        self._dark, self._use = self._t(np.concatenate(dark)), torch.as_tensor(np.concatenate(use), device=self.device)

    def _t(self, x) -> torch.Tensor:
        return torch.as_tensor(np.asarray(x), dtype=torch.float32, device=self.device)

    def _arm(self, delay: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The hand frame at the moment every picture was taken: rotations and places, ``(guesses, frames, ...)``."""
        t = (self._when[None] - delay[:, None].double()).contiguous()
        i = torch.searchsorted(self._t_arm, t).clamp(1, len(self._t_arm) - 1)
        a, b = self._t_arm[i - 1], self._t_arm[i]
        k = ((t - a) / (b - a).clamp(min=1e-6)).clamp(0, 1).float()[..., None]
        return (_matrices(self._quat[i - 1] * (1 - k) + self._quat[i] * k),
                self._pos[i - 1] * (1 - k) + self._pos[i] * k)

    @torch.no_grad()
    def per_sweep(self, guesses, points: torch.Tensor | None = None, batch: int = 16) -> torch.Tensor:
        """The score of every guess on every sweep, ``(guesses, sweeps)``. ``points``: use only these grid points."""
        guesses = torch.as_tensor(np.asarray(guesses) if not torch.is_tensor(guesses) else guesses,
                                  dtype=torch.float32, device=self.device).reshape(-1, len(NAMES))
        grid = self._grid if points is None else self._grid[:, points]
        dark, use = (x if points is None else x[:, points] for x in (self._dark, self._use))
        n_sweeps, middle = len(self.names), self._t(self.middle_m * 1000.0)
        want = torch.zeros(n_sweeps, device=self.device).index_add_(0, self._sweep, use.float().sum(1))
        out = []
        for g in guesses.split(batch):
            hand = torch.einsum("bij,jn->bin", _euler(g[:, 0:3]), grid) + g[:, 3:6, None]
            R, place = self._arm(g[:, 12])
            base = torch.einsum("bfij,bjn->bfin", R, hand) + place[..., None]
            back = base - (middle + g[:, 9:12])[:, None, :, None]          # undo the correction of the phantom
            base = torch.einsum("bji,bfjn->bfin", _euler(g[:, 6:9]), back) + middle[None, None, :, None]
            M = self._mm_from_base
            mm = torch.einsum("ij,bfjn->bfin", M[:3, :3], base) + M[:3, 3][:, None] * 1000.0
            V = self._voxel_from_mm
            vox = torch.einsum("ij,bfjn->bfin", V[:3, :3], mm) + V[:3, 3][:, None]
            at = (2 * vox / self._size[:, None] - 1).permute(0, 1, 3, 2)[..., [2, 1, 0]]
            stood, tissue = torch.nn.functional.grid_sample(
                self._volume.expand(len(g), -1, -1, -1, -1), at[:, None], align_corners=True)[:, :, 0].unbind(1)
            ok = ((tissue > 0.5) & use[None]).float()

            def total(x):
                return torch.zeros(len(x), n_sweeps, device=self.device).index_add_(1, self._sweep, x.sum(-1))

            n = total(ok).clamp(min=1.0)
            ms, md = total(stood * ok) / n, total(dark[None] * ok) / n
            vs = (total(stood ** 2 * ok) / n - ms ** 2).clamp(min=1e-9)
            vd = (total(dark[None] ** 2 * ok) / n - md ** 2).clamp(min=1e-9)
            r = (total(stood * dark[None] * ok) / n - ms * md) / torch.sqrt(vs * vd)
            out.append(r * (n / want / 0.85).clamp(max=1.0))               # a picture mostly outside tissue explains nothing
        return torch.cat(out)

    def score(self, guesses, points: torch.Tensor | None = None) -> torch.Tensor:
        return self.per_sweep(guesses, points).mean(1)

    # ----------------------------------------------------------------------- the search
    def search(self, start, spread=SPREAD, rounds: int = 26, population: int = 192, share: float = 1.0,
               around=None, seed: int = 0) -> tuple[float, np.ndarray]:
        """Cross-entropy search from ``start``. ``share``: score on this share of the grid points.

        ``around`` (default: ``start``) is the point the limits are measured from.
        """
        rng = torch.Generator(device=self.device).manual_seed(seed)
        start, spread = self._t(start), self._t(spread)
        limit, origin = self._t(LIMIT), start if around is None else self._t(around)
        n = self._grid.shape[1]
        points = torch.randperm(n, generator=rng, device=self.device)[: int(share * n)] if share < 1 else None
        mean, sigma, best, best_value = start.clone(), spread.clone(), start.clone(), -9.0
        for _ in range(rounds):
            g = mean + sigma * torch.randn(population, len(NAMES), generator=rng, device=self.device)
            g[0] = mean
            g = torch.maximum(torch.minimum(g, origin + limit), origin - limit)
            v = self.score(g, points)
            top = v.topk(max(6, population // 8))
            if float(top.values[0]) > best_value:
                best_value, best = float(top.values[0]), g[top.indices[0]].clone()
            elite = g[top.indices]
            mean = 0.3 * mean + 0.7 * elite.mean(0)
            sigma = 0.35 * sigma + 0.65 * 1.2 * elite.std(0) + 0.004 * spread
        return best_value, best.cpu().numpy().astype(float)


# --------------------------------------------------------------------------- rotations in batches
def _continuous_quaternions(R: np.ndarray) -> np.ndarray:
    """``(x, y, z, w)`` quaternions without sign flips between neighbours, so that they can be interpolated."""
    from scipy.spatial.transform import Rotation

    q = Rotation.from_matrix(R).as_quat()
    flip = np.cumprod(np.r_[1.0, np.where((q[1:] * q[:-1]).sum(1) < 0, -1.0, 1.0)])
    return q * flip[:, None]


def _matrices(q: torch.Tensor) -> torch.Tensor:
    x, y, z, w = torch.unbind(q / torch.linalg.norm(q, dim=-1, keepdim=True), -1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1).view(*x.shape, 3, 3)


def _euler(deg: torch.Tensor) -> torch.Tensor:
    """``Rz @ Ry @ Rx`` of ``(B, 3)`` angles, as :func:`_rotation`."""
    (cx, cy, cz), (sx, sy, sz) = (f(torch.deg2rad(deg)).unbind(1) for f in (torch.cos, torch.sin))
    return torch.stack([cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx,
                        sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx,
                        -sy, cy * sx, cy * cx], 1).view(-1, 3, 3)
