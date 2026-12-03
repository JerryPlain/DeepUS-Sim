<div align="center">

# DeepUS-Sim

**Robotic ultrasound simulation from CBCT, calibrated against real robot sweeps**

[![Python](https://img.shields.io/badge/python-3.10%E2%80%933.12-3776AB?logo=python&logoColor=white)](#installation)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org)
[![Genesis](https://img.shields.io/badge/physics-Genesis-6f42c1)](https://github.com/Genesis-Embodied-AI/Genesis)
[![Robot](https://img.shields.io/badge/robot-Franka%20FR3-555555)](https://github.com/google-deepmind/mujoco_menagerie/tree/main/franka_fr3)
[![Tests](https://github.com/JerryPlain/DeepUS-Sim/actions/workflows/tests.yml/badge.svg)](https://github.com/JerryPlain/DeepUS-Sim/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

<img src="docs/assets/scan.gif" width="100%" alt="Franka FR3 scanning the phantom in Genesis, next to the simulated ultrasound"/>

<sub>The robot replays a real, registered sweep in Genesis while holding ~5 N of contact (left); the
ultrasound is simulated at the pose the robot actually reached, with the liver label projected for
free (right).</sub>

</div>

DeepUS-Sim turns a **CBCT scan** of a phantom and a handful of **robot-collected ultrasound
sweeps** into a simulator that produces *aligned* ultrasound data at scale:
**US image · probe pose · anatomy mask · contact force** -- for poses the robot never visited.

Real data enters at exactly three points, and everything downstream is synthesized:

| Real data is used for | How |
|---|---|
| **geometry** -- which CBCT plane each US frame shows | calibrated rig chain, **skin seat**, **LC2** image registration |
| **appearance** -- what a CBCT plane should look like as US | physics model + learned translator (**CUT**) trained on registered pairs |
| **pose prior** -- how the probe is actually held | novel views are **tilts of real poses**, never mesh normals |

<p align="center"><img src="docs/assets/pipeline.png" width="100%" alt="DeepUS-Sim pipeline"/></p>

## Highlights

- **Pixel-aligned real-to-sim.** The probe fan is fitted from B-mode frames and the CBCT is sampled
  *directly on the US pixel grid*, so CBCT, labels and the real frame line up by construction
  (no crop-and-resize).
- **Registration that respects the skin.** Every in-contact frame touched the skin, so the probe
  face must lie on the CT body surface. Enforcing this removes a 10 cm error of the measured
  placement; one bounded rigid LC2 correction per sweep removes the rest (LC2 0.13 → 0.31).
- **Three renderers on one interface.** Rule-based *physics* B-mode (attenuation, shadowing,
  speckle), a learned *CUT* translator, and *physics-refined* (physics input, learned texture).
- **Novel views that stay valid.** Probe *tilts* on real scan lines give 26° of new beam
  orientation while the whole fan stays inside the CT.
- **Free labels.** Organ masks come from projecting the CBCT label volume at the same pose,
  confidence-cropped to what the US actually shows.
- **Physics in the loop.** A Franka FR3 with the real probe mesh force-servos onto the phantom in
  Genesis; only poses that are both reached and in contact are kept.
- **US-specific realism checks.** Real US darkens with depth; the AUC of real-vs-generated
  *deep-field confidence* exposes renderers that lack this physics, and a frame-diversity score
  catches generators that collapse to near-identical images.

<p align="center">
  <img src="docs/assets/overview.png" width="100%" alt="Registered frames through the simulator"/>
  <br/>
  <em>Two LC2-registered frames: (a) real B-mode; (b) CBCT sampled on the US grid; (c) the projected
  liver label over the real frame; (d)&ndash;(e) simulated US; (f) the same contact point with the
  probe tilted, a view that was never recorded.</em>
</p>

## Results

Phantom study: one abdominal CBCT (0.81 mm), 15 robotic sweeps (6 309 frames), Franka FR3 with a
convex probe.

| Stage | Result |
|---|---|
| US fan fit | radius 64.7 mm, FOV 57.1°, depth 93.2 mm (apex 348 px above the frame) |
| Skin seat | the measured placement put the in-contact probe faces **101 mm inside the body** (IQR 98.5-104 mm, 557 frames); one translation along the beam puts them on the skin |
| LC2 registration (150 frames) | LC2 0.254 → **0.314** after seating (0.127 → 0.225 without it); median correction 6.3 mm / 6.5°; probe faces 1 mm from the skin (median) |
| Novel tilt views | 236 poses in 16 fanned sweeps: beam novelty 26.5°, content novelty 0.53 (1 - NCC to the nearest real slice), fan coverage ≥ 0.90 |

### Renderers and downstream use

All numbers below are from the corrected (skin-seated) registration.

<p align="center"><img src="docs/assets/results.png" width="100%" alt="Renderer fidelity, depth attenuation and segmentation"/></p>

<sub><b>(a)</b> Paired against unpaired CUT on 150 held-out registered frames; per metric the longer bar is
scaled to 1, values printed. <b>(b)</b> Deep-field confidence of 236 novel views against 150 real frames:
real US darkens with depth and varies widely, every renderer is too bright and too uniform in the far
field. <b>(c)</b> Liver segmentation on real test frames (SAM2 encoder frozen, trained head), 80 real training
frames alone or with 236 generated ones; one marker per seed, bars at the mean, grey band: real-only Dice
range.</sub>

| | CUT | physics | physics-refined |
|---|:---:|:---:|:---:|
| deep-field confidence, AUC vs real (0.5 = indistinguishable) | 0.65 | **0.59** | 0.77 |
| frame diversity (real US: 0.074) | **0.064** | 0.039 | 0.009, collapsed |
| far-field bright band, share of novel views | 94 % | **0 %** | **0 %** |
| real-vs-generated classifier on SAM2 features (C2ST AUC) | 1.00 | 1.00 | 1.00 |
| segmentation Dice / NSD@3 mm, with generated frames | 0.458 / 0.346 | 0.446 / 0.355 | 0.452 / 0.340 |

Real frames alone reach Dice 0.460 &plusmn; 0.008 and NSD@3 mm 0.333 &plusmn; 0.022 (3 seeds).

**What this says.**

- **Geometry is the solid part.** Pixel-aligned slices, free labels and novel tilts all hold up. Paired
  training on registered frames beats unpaired translation on every fidelity metric (SSIM 0.27 vs 0.10).
- **Appearance is the bottleneck.** No renderer passes as real: a linear probe on SAM2 features separates
  every one from real US perfectly.
  - The learned CUT comes closest to the real speckle and texture statistics, but does not learn the
    depth attenuation: 94 % of its novel views keep a bright far field.
  - The physics model gets the attenuation right but not the texture.
  - The physics-refined hybrid collapses to near-identical frames; only the diversity check shows it.
- **So generated data does not move segmentation yet.** Adding 236 generated frames to 80 real ones changes
  Dice and NSD by less than the seed spread (&plusmn; 0.02), for every renderer. A renderer that passes the
  depth and diversity checks is the step that should change this.

## Installation

```bash
git clone https://github.com/JerryPlain/DeepUS-Sim.git && cd DeepUS-Sim
conda create -n deepussim python=3.11 -y && conda activate deepussim
pip install -e ".[torch,dev]"          # core + learned renderers + tests
pip install -e ".[sim]"                # optional: Genesis physics (GPU, or CPU via Mesa EGL)
pip install -e ".[rosbag]"             # optional: read ROS1 bags without ROS
pip install "git+https://github.com/facebookresearch/sam2.git"   # optional: segmentation benchmark
```

The geometric core (reslicing, LC2, physics renderer, evaluation) needs only NumPy / SciPy /
SimpleITK and runs on a CPU. For clusters, [`apptainer/`](apptainer) packages the GPU stack
(Genesis + PyTorch + CUDA); `python scripts/check_sim.py` checks that the physics scene runs.

### Tests

```bash
pytest                                  # 40 tests, synthetic data only, < 1 min on a CPU
```

## Data

Data is not part of the repository. The scripts expect:

```
data/
├── cbct/
│   ├── CBCT.mhd (+ .raw)        CBCT intensity volume (DICOM-LPS mm)
│   ├── labels.nrrd              TotalSegmentator labels on the same grid (liver = 2)
│   ├── labels_colortable.csv    label id -> organ name
│   └── phantom_surface.stl      phantom surface (mm, CBCT frame) -- only for --sim
├── rosbags/scan*.bag            robotic sweeps (ROS1): /frame_grabber/us_img, /fr3/state/current_pose
└── sequences/scan*.npz          produced by scripts/extract_rosbags.py
```

The rig calibration (hand-eye, phantom placement, US pixel spacing) lives in
[`src/deepussim/calib/rig.py`](src/deepussim/calib/rig.py); the fitted probe fan in
[`configs/us_fan.json`](configs/us_fan.json). To use your own rig, replace those two -- see
[`docs/collecting_data.md`](docs/collecting_data.md) for what to record.

## Pipeline

Every step is a script with `--help`; defaults follow the layout above.

```bash
# 1  Real-to-Sim: calibrate and register --------------------------------------------------
python scripts/extract_rosbags.py data/rosbags/scan*.bag       # bags -> pose-synced sequences
python scripts/fit_us_fan.py --sequence data/sequences/scan1.npz # -> configs/us_fan.json
python scripts/seat_on_skin.py                                  # checks / re-measures SKIN_SEAT_MM
python scripts/register_lc2.py                                  # -> data/lc2/scan*.npz
python scripts/build_pairs.py                                   # -> data/pairs/pairs.npz (CBCT <-> US)
python scripts/build_pairs.py --source physics --out data/pairs_physics/pairs.npz

# 2  Renderers (GPU) ------------------------------------------------------------------------
python scripts/train_renderer.py --out runs/cut_paired                          # paired CUT
python scripts/train_renderer.py --lambda-pair 0 --out runs/cut_unpaired        # unpaired CUT
python scripts/train_renderer.py --pairs data/pairs_physics/pairs.npz --out runs/cut_physics_refined
python scripts/eval_renderer.py --ckpt paired=runs/cut_paired/generator.pt \
                                --ckpt unpaired=runs/cut_unpaired/generator.pt

# 3  Sim-to-Scale: novel views, labels, physics --------------------------------------------
python scripts/generate_trajectories.py                         # -> data/trajectories/tilt.npz
python scripts/render_poses.py --renderer physics-refined --ckpt runs/cut_physics_refined/generator.pt
python scripts/eval_novel_views.py --rendered data/rendered/physics-refined/rendered_us.npz
python scripts/generate_dataset.py --renderer physics --out data/dataset/physics       # CPU
python scripts/generate_dataset.py --renderer physics --sim --mesh data/cbct/phantom_surface.stl \
                                   --out data/dataset/physics_sim                       # GPU, + force

# 4  Does the generated data help? ------------------------------------------------------------
python scripts/eval_physics_realism.py --gen cut=data/rendered/cut/rendered_us.npz \
                                       --gen physics=data/rendered/physics/rendered_us.npz
python scripts/build_liver_dataset.py real
python scripts/build_liver_dataset.py generated --rendered data/rendered/cut/rendered_us.npz --name gen_cut
python scripts/train_segmentation.py --sam2-ckpt sam2.1_hiera_small.pt --gen-split gen_cut --out runs/seg/B_cut_s0
python scripts/eval_c2st.py --sam2-ckpt sam2.1_hiera_small.pt --gen data/rendered/cut/rendered_us.npz
```

GPU jobs have SLURM templates in [`slurm/`](slurm). The figures in this README are produced by
`scripts/plot_pipeline.py`, `scripts/plot_overview.py` and `scripts/plot_results.py` (vector PDF + PNG,
LaTeX typography), the animation by `scripts/render_scan_animation.py` (Genesis renders offscreen, also
on a CPU).

## How it works

<details>
<summary><b>Geometric chain</b></summary>

A US pixel reaches the CBCT voxel it images through

```
p_cbct = T_cbct<-world · T_world<-ee(t) · T_ee<-probe · T_probe<-pixel · p_pixel
         placement       robot FK         hand-eye      fitted fan
```

`T_a<-b` maps points from frame *b* to frame *a*. Only the hand-eye (probe mount: Rz(-45°),
183 mm stand-off) and the placement are calibrated constants. The placement combines the measured
phantom pose, a belly-up lie-down Rx(90°)·Rz(180°), and a *skin seat*: without it every
in-contact probe face lands ~10 cm inside the body, so one translation along the beam moves the
faces onto the CT skin, where the real probe was. The fan maps display pixels to probe
millimetres with a pure scale-and-shift, `x = (col - apex_x)·s`, `z = (row - apex_y)·s - r0`.
</details>

<details>
<summary><b>LC2 registration</b></summary>

LC2 (Wein et al.) explains each local US patch as `a·CT + b·|∇CT| + c` and reports the
variance-weighted share of US variance explained. Starting from the calibrated poses, a bounded
Powell search (±15 mm, ±15°) finds one rigid correction per sweep that maximises the mean LC2 of
10 frames. Fan coverage is reported alongside LC2: on a low-texture phantom, LC2 can be "gamed" by
grazing the surface, which shows up as falling coverage. The per-sweep correction then applies to
every frame of the sweep.
</details>

<details>
<summary><b>Renderers</b></summary>

* **physics** -- along each scan line: interface reflection + diffuse backscatter, round-trip
  attenuation with TGC, cumulative-transmission shadowing, log-normal speckle, log compression.
* **CUT** -- ResNet generator with PatchGAN + PatchNCE losses (contrastive unpaired translation);
  the *paired* variant adds a weak L1 (λ = 0.05) to the LC2-registered frame.
* **physics-refined** -- the same CUT generator trained with the physics render as input, so it
  only has to add texture to correct depth physics.
</details>

<details>
<summary><b>Novel views and free labels</b></summary>

The CBCT covers a small volume that the real sweeps already traversed, so translating the probe to
new places pushes the fan out of the volume. Rocking the probe (±8-24° lateral, ±12° elevation)
around real contact points instead cuts new anatomy at the same spot. Each candidate is clipped to
≥ 90 % fan coverage and sweeps are ranked by orientation novelty. Labels are sampled from the
label volume at the same pose and cropped where the random-walk confidence map (Karamalis et al.)
is below 0.05, i.e. where the US shows nothing reliable.
</details>

## Repository structure

```
DeepUS-Sim/
├── src/deepussim/
│   ├── geometry.py        SE(3), rotations, quaternions
│   ├── data/              volumes, recorded sequences, rosbag extraction, dataset records
│   ├── calib/             rig chain (rig.py) and the fitted US fan (fan.py)
│   ├── reslice.py         CBCT / labels -> polar grid or US display grid
│   ├── lc2.py             LC2 metric and pose refinement
│   ├── trajectory.py      novel views by probe tilt, keyframe sampling
│   ├── render/            physics B-mode, CUT networks and losses, generator inference
│   ├── labels.py          projected organ masks with confidence cropping
│   ├── eval/              realism, deep-field confidence, segmentation metrics
│   ├── sim/               Genesis scene: FR3 + probe + phantom (+ vendored FR3 model)
│   ├── scaleup.py         aligned (image, pose, mask, force) dataset writer
│   ├── downstream/        SAM2 liver-segmentation benchmark
│   └── viz/               paper figure style
├── scripts/               one script per pipeline step (see above)
├── configs/us_fan.json    fitted probe fan
├── slurm/  apptainer/     cluster job templates, GPU container
└── tests/                 unit tests on synthetic data
```

## Limitations

* One phantom and one CBCT: the simulator is calibrated for this anatomy and probe only.
* The real probe pressed straight down in every sweep, so tilted views extrapolate in orientation;
  tilt-specific appearance has not been validated against tilted real US.
* Reslicing is rigid (no tissue deformation under probe pressure); the physics renderer fills the
  air left under the curved probe face with coupling medium instead.
* The skin seat is one translation for the whole session; per-sweep differences are left to LC2.
* LC2 saturates before millimetre accuracy on the low-texture phantom.
* The CUT renderer does not reproduce depth attenuation: 94 % of its novel views keep a bright far
  field. The physics-refined renderer collapses to near-identical frames.

## Acknowledgements

The FR3 model is from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)
(Apache-2.0, see [`src/deepussim/sim/assets/franka_fr3/LICENSE`](src/deepussim/sim/assets/franka_fr3/LICENSE)).
DeepUS-Sim builds on [Genesis](https://github.com/Genesis-Embodied-AI/Genesis),
[CUT](https://github.com/taesungp/contrastive-unpaired-translation),
[SAM 2](https://github.com/facebookresearch/sam2) and
[TotalSegmentator](https://github.com/wasserth/TotalSegmentator), and on the LC2 metric
(Wein et al., MICCAI 2008 / 2013) and US confidence maps (Karamalis et al., MedIA 2012).

## Contributing

Issues and pull requests are welcome. Before opening a pull request, please run

```bash
ruff check src scripts tests && pytest
```

New functionality should come with a unit test on synthetic data (see [`tests/`](tests)), so the
suite keeps running without the real scans or a GPU.

## License

DeepUS-Sim is released under the [MIT License](LICENSE). The vendored Franka FR3 model in
[`src/deepussim/sim/assets/franka_fr3`](src/deepussim/sim/assets/franka_fr3) keeps its original
Apache-2.0 license.
