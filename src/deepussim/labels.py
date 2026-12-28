"""Free per-frame anatomy masks: project the CBCT label volume onto the US display grid.

Sampling the label volume (nearest neighbour) at the same pose and on the same fitted fan as
the CBCT intensity gives a segmentation mask that is pixel-aligned with the US frame -- no
outlining of single frames. Alignment to the *US itself* comes from the calibrated pose plus the
fitted fan.

A projected label also claims tissue where the US shows nothing (acoustic shadow, deep
attenuated field). Masks are therefore **confidence-cropped** ("A1" rule):

* projected organ area <  ``min_cov``                -> negative frame (empty mask, kept);
* organ pixels with confidence < ``crop_floor``      -> removed;
* visible organ area   <  ``min_kept_cov``           -> gated (frame dropped: all in shadow);
* otherwise                                          -> positive frame with the cropped mask.

The label itself has to be right: look at it on slices of the CBCT *and* on real frames. Networks
trained on patients fail on a phantom; ``scripts/outline_organ.py`` outlines an organ from seeds.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .eval.confidence import confidence_map

LIVER = 2   # id in data/cbct/liver.nrrd


@dataclass
class MaskRule:
    min_cov: float = 0.02        # projected organ share to count as a candidate
    crop_floor: float = 0.05     # drop organ pixels below this confidence
    min_kept_cov: float = 0.01   # visible organ share needed to keep a positive


@dataclass
class MaskDecision:
    mask: np.ndarray | None      # None -> gated (drop the frame)
    decision: str                # "positive" | "negative" | "gated"
    organ_cov: float
    conf_in_organ: float         # -1 for negatives


def clean_organ_mask(us: np.ndarray, organ: np.ndarray, rule: MaskRule | None = None) -> MaskDecision:
    """Apply the confidence-crop rule to one projected binary organ mask."""
    rule = rule or MaskRule()
    organ = np.asarray(organ, bool)
    cov = float(organ.mean())
    if cov < rule.min_cov:
        return MaskDecision(np.zeros(organ.shape, np.uint8), "negative", cov, -1.0)
    conf = confidence_map(us)
    cropped = organ & (conf >= rule.crop_floor)
    conf_in = float(conf[organ].mean())
    if float(cropped.mean()) < rule.min_kept_cov:
        return MaskDecision(None, "gated", cov, conf_in)
    return MaskDecision(cropped.astype(np.uint8), "positive", cov, conf_in)


def load_label_names(colortable: Path) -> dict[int, str]:
    """``id -> organ name`` from a 3D Slicer colour table CSV."""
    names = {0: "background"}
    path = Path(colortable)
    if path.exists():
        for line in path.read_text().splitlines()[1:]:
            parts = [p.strip().strip('"') for p in line.split(",")]
            if len(parts) >= 2 and parts[0].isdigit():
                names[int(parts[0])] = parts[1]
    return names
