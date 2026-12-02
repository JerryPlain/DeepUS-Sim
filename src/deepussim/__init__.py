"""DeepUS-Sim: robotic ultrasound simulation from CBCT, calibrated against real robot sweeps.

Subpackages
-----------
``geometry``      SE(3) / quaternion primitives
``data``          CBCT volumes, recorded sweeps, scale-up records (+ rosbag extraction)
``calib``         rig chain (hand-eye, belly-up placement) and the fitted US fan
``reslice``       CBCT / labels -> US polar grid or US display grid
``lc2``           LC2 similarity + calibrated, bounded pose refinement
``trajectory``    novel views by probe tilt; keyframe sampling
``render``        physics B-mode, CUT translator, generator inference
``labels``        free organ masks (label projection + confidence cropping)
``eval``          realism, deep-field confidence (physics realism), segmentation metrics
``sim``           Genesis FR3 + probe + phantom (contact force)       [optional: genesis]
``scaleup``       write aligned (image, pose, mask, force) datasets
``downstream``    SAM2 liver-segmentation benchmark                    [optional: sam2]

Heavy dependencies (torch, genesis, sam2, rosbags) are imported lazily.
"""

__version__ = "0.1.0"
