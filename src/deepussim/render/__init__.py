"""US appearance models.

* :mod:`.physics` -- rule-based acoustic B-mode model (attenuation, shadowing, speckle).
* :mod:`.cut` / :mod:`.networks` -- learned CUT translator (torch).
* :mod:`.neural` -- inference with a trained generator.

Three renderers are built from these (see ``scripts/render_poses.py``):

==================  =====================================================================
``cut``             CBCT sector  --G_cut-->  US
``physics``         CBCT sector  --bmode-->  US
``physics-refined`` CBCT sector  --bmode-->  physics US  --G_refine-->  US (texture refined)
==================  =====================================================================
"""

from .physics import PhysicsParams, bmode, render_display

__all__ = ["PhysicsParams", "bmode", "render_display"]
