"""3D volumes (CBCT intensity, label maps) with their voxel -> millimetre affine.

A :class:`Volume` is a voxel array indexed ``(i, j, k)`` plus a 4x4 affine mapping voxel
indices to world millimetres::

    p_mm = affine @ [i, j, k, 1]

Every format is read through SimpleITK, so all volumes share one convention: DICOM / LPS
millimetres (``+x = Left, +y = Posterior, +z = Superior``) and ``i, j, k == x, y, z``.
The intensity and label volumes of one CBCT share the same affine; reslicing both at the
same probe pose is what makes anatomy masks free.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Volume:
    data: np.ndarray      # (ni, nj, nk)
    affine: np.ndarray    # 4x4, voxel (i, j, k) -> mm

    def __post_init__(self) -> None:
        self.data = np.asarray(self.data)
        self.affine = np.asarray(self.affine, dtype=float)
        if self.data.ndim != 3:
            raise ValueError(f"volume data must be 3D, got {self.data.shape}")
        if self.affine.shape != (4, 4):
            raise ValueError(f"affine must be 4x4, got {self.affine.shape}")

    @property
    def shape(self) -> tuple[int, int, int]:
        return tuple(self.data.shape)  # type: ignore[return-value]

    @property
    def spacing(self) -> np.ndarray:
        """Voxel size (mm) along each axis."""
        return np.linalg.norm(self.affine[:3, :3], axis=0)

    def mm_to_voxel(self, pts_mm: np.ndarray) -> np.ndarray:
        """``(N, 3)`` mm points -> fractional voxel indices."""
        pts = np.atleast_2d(np.asarray(pts_mm, dtype=float))
        inv = np.linalg.inv(self.affine)
        return pts @ inv[:3, :3].T + inv[:3, 3]

    def voxel_to_mm(self, vox: np.ndarray) -> np.ndarray:
        """``(N, 3)`` voxel indices -> mm points."""
        v = np.atleast_2d(np.asarray(vox, dtype=float))
        return v @ self.affine[:3, :3].T + self.affine[:3, 3]

    def center_mm(self) -> np.ndarray:
        """World position of the volume centre."""
        return self.voxel_to_mm((np.array(self.shape) - 1) / 2.0)[0]


def _affine_from_sitk(img) -> np.ndarray:
    """Voxel -> LPS mm affine of a SimpleITK image: ``direction @ diag(spacing)`` + origin."""
    affine = np.eye(4)
    direction = np.asarray(img.GetDirection(), dtype=float).reshape(3, 3)
    affine[:3, :3] = direction @ np.diag(np.asarray(img.GetSpacing(), dtype=float))
    affine[:3, 3] = np.asarray(img.GetOrigin(), dtype=float)
    return affine


def load_volume(path, dtype=np.float32) -> Volume:
    """Load ``.mhd`` / ``.nrrd`` / ``.nii(.gz)`` or a DICOM-series directory.

    SimpleITK returns arrays as ``(z, y, x)``; they are transposed to ``(x, y, z)`` so the
    array indices match the affine (``i == x``).
    """
    import SimpleITK as sitk

    path = Path(path)
    if path.is_dir():
        ids = sitk.ImageSeriesReader.GetGDCMSeriesIDs(str(path))
        if not ids:
            raise FileNotFoundError(f"no DICOM series under {path}")
        reader = sitk.ImageSeriesReader()
        reader.SetFileNames(sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(path), ids[0]))
        img = reader.Execute()
    else:
        img = sitk.ReadImage(str(path))
    data = np.transpose(sitk.GetArrayFromImage(img), (2, 1, 0))
    if dtype is not None:
        data = data.astype(dtype)
    return Volume(data=data, affine=_affine_from_sitk(img))


def save_volume(path, volume: Volume) -> None:
    """Write a volume with SimpleITK (format from the extension). Affine must be axis-scaled."""
    import SimpleITK as sitk

    img = sitk.GetImageFromArray(np.transpose(volume.data, (2, 1, 0)))
    spacing = volume.spacing
    img.SetSpacing(spacing.tolist())
    img.SetOrigin(volume.affine[:3, 3].tolist())
    img.SetDirection((volume.affine[:3, :3] / spacing).ravel().tolist())
    sitk.WriteImage(img, str(path))
