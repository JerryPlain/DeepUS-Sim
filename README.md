<div align="center">

# DeepUS-Sim

**Real-to-Sim Robotic Ultrasound from CBCT**

[![Python](https://img.shields.io/badge/python-3.10%E2%80%933.12-3776AB?logo=python&logoColor=white)](#installation)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org)
[![Genesis](https://img.shields.io/badge/physics-Genesis-6f42c1)](https://github.com/Genesis-Embodied-AI/Genesis)
[![Robot](https://img.shields.io/badge/robot-Franka%20FR3-555555)](https://github.com/google-deepmind/mujoco_menagerie/tree/main/franka_fr3)
[![Tests](https://github.com/JerryPlain/DeepUS-Sim/actions/workflows/tests.yml/badge.svg)](https://github.com/JerryPlain/DeepUS-Sim/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

<a href="docs/assets/trailer.mp4"><img src="docs/assets/trailer.gif" width="100%" alt="The FR3 replaying a recorded sweep in Genesis, the real robot collecting data, and the simulated against the real ultrasound"/></a>

<sub>The FR3 replays a recorded, registered sweep in Genesis on the phantom built from its CBCT, force-servoed
onto the skin (median 4.3 N); the US plane is drawn where it cuts the body. The real robot slides in, filmed
from the same side during data collection (not the same sweep). Below: at each recorded pose, the CBCT on
the US plane, the physics-based and the learned (CUT) US, and the real B-mode.
<a href="docs/assets/trailer.mp4">Full video (1080p, 60 fps)</a> &middot; <a href="docs/assets/trailer_4k.mp4">4K</a>
&middot; <code>scripts/render_trailer.py</code>;
the robot-side animation is <a href="docs/assets/scan.gif">scan.gif</a>.</sub>

**[Interactive demo](https://jerryplain.github.io/DeepUS-Sim/)**: drag the probe across a synthetic abdomen, tilt it,
and watch the ultrasound, the CBCT plane and its label form live in your browser.

**[Explained video](https://jerryplain.github.io/DeepUS-Sim/#video)**: the whole project in two minutes, with a voice.

</div>

DeepUS-Sim asks whether **one cone-beam CT (CBCT) and a handful of robot-collected ultrasound sweeps** of the same
phantom can be turned into **many labelled ultrasound images that help a model on real data**. It runs
one loop, **Real &rarr; Sim &rarr; Real**:

1. **Real &rarr; Sim.** Every real US frame is registered to the CBCT, so the simulator knows which CBCT
   plane each frame shows.
2. **Sim.** Ultrasound is rendered from any CBCT plane (three renderers), and the data is scaled up by
   tilting the probe at real contact points. Every generated view comes with its pose and an organ
   label for free.
3. **Sim &rarr; Real.** The generated images are checked for realism, added to the training set of a
   downstream model, and the model is **tested on held-out real sweeps**. Nothing is deployed on the
   robot: *real* means evaluated on real data.

<p align="center"><img src="docs/assets/pipeline.png" width="100%" alt="DeepUS-Sim: the real to sim to real loop"/></p>

## Highlights

- **Pixel-aligned real-to-sim.** The probe fan is fitted from B-mode frames and the CBCT is sampled
  *directly on the US pixel grid*, so CBCT, labels and the real frame line up by construction.
- **Registration that respects the skin.** Every in-contact frame touched the skin, so the probe face
  must lie on the CBCT body surface. Enforcing this removes a 10 cm error of the measured placement; one
  bounded rigid LC2 correction per sweep removes the rest.
- **Three renderers on one interface.** An interpretable *physics* B-mode model, a learned *CUT*
  translator, and *physics-refined* (physics first, learned texture on top).
- **Scale-up that stays valid.** New views come from tilting the probe at real contact points: new
  anatomy is cut while the fan stays inside the CBCT and the probe orientation stays close to how it
  was really held. Labels are projected from the CBCT for free.
- **US-specific quality checks.** Depth attenuation, frame diversity and a real-vs-generated classifier
  catch renderers that look plausible but are not real-like, including one that collapsed.
- **Robot in the loop (optional).** A Franka FR3 with the real probe mesh can force-servo onto the
  phantom in Genesis, keeping only poses that are reached and in contact.

## How it works

### 1 &nbsp; Real &rarr; Sim: register every frame to the CBCT

Phantom study: one abdominal CBCT (0.81 mm), 15 robotic sweeps (6 309 frames), a Franka FR3 with a
convex probe.

<p align="center"><img src="docs/assets/overview.png" width="100%" alt="Registered frames through the simulator"/></p>

<sub>Two registered frames: (a) real B-mode; (b) CBCT sampled on the US grid at the registered pose; (c) the
liver label projected from the CBCT; (d)&ndash;(e) simulated US; (f) the same contact point with the probe
tilted, a view that was never recorded.</sub>

| Stage | Result |
|---|---|
| US fan fit | radius 64.7 mm, FOV 57.1&deg;, depth 93.2 mm |
| Skin seat | the measured placement put the in-contact probe faces **101 mm inside the body** (IQR 98.5-104 mm, 557 frames); one translation along the beam puts them on the skin |
| LC2 registration (150 frames, 10 per sweep) | LC2 0.254 &rarr; **0.314** (0.127 &rarr; 0.225 without the skin seat); median correction 6.3 mm / 6.5&deg;; probe faces 1 mm from the skin (median) |

### 2 &nbsp; Sim: from CBCT to ultrasound

A CBCT measures X-ray attenuation, not acoustic impedance, so no CBCT slice *is* an ultrasound image.
Unlike a diagnostic CT, its intensities are not calibrated Hounsfield units, so nothing here assumes HU:
every slice is percentile-normalised, and the skin threshold lies midway between air and tissue.
DeepUS-Sim converts the CBCT plane under the probe in three ways:

<p align="center"><img src="docs/assets/renderers.png" width="100%" alt="Three ways from CBCT to ultrasound"/></p>

- **physics** treats CBCT intensity as an impedance proxy and walks down every scan line: reflection
  at interfaces, diffuse backscatter, round-trip attenuation with gain compensation, shadowing behind
  strong reflectors, multiplicative speckle and log compression. No training; every step is visible.
- **CUT** learns the CBCT-to-US mapping from the 150 registered frames (contrastive unpaired translation
  with a weak L1 to the registered real frame).
- **physics-refined** feeds the physics B-mode to the same generator, which then only has to add
  texture.

### 3 &nbsp; Sim: scale up by tilting the probe

In the simulator any plane through the CBCT can be cut, but a cut is only useful data if three things
hold: the fan stays **inside the CBCT** (it covers a small volume that the real sweeps already
traversed), the probe could **physically be there** (on the skin, reachable), and the view stays
**close to how the probe was really held** (the renderers learned from those poses). Moving the probe
to new places breaks the first; tilting it at a real contact point keeps all three and still cuts new
anatomy.

<p align="center"><img src="docs/assets/scaleup.png" width="100%" alt="Scaling up by tilting the probe at real contact points"/></p>

Each of the 15 sweeps is resampled to 16 poses and tilted by &plusmn;8, 16 and 24&deg; across the probe and
0 / &plusmn;12&deg; along it: 4 320 candidate views. Views whose fan is less than 90 % inside the CBCT are
dropped (3 788 remain), and the 16 sweeps with the newest beam directions are kept: **236 views, 26.5&deg;
from the nearest real beam on average, with half of the image content new** (1 - NCC = 0.53). Every
view is rendered and labelled automatically; the denser the tilt grid, the more views.

### 4 &nbsp; Sim &rarr; Real: is the generated data useful on real data?

<p align="center"><img src="docs/assets/results.png" width="100%" alt="Renderer fidelity, depth attenuation and segmentation"/></p>

<sub><b>(a)</b> Paired against unpaired CUT on the 150 registered frames (the frames both were trained on);
per metric the longer bar is scaled to 1. <b>(b)</b> Deep-field confidence of the 236 generated views
against 150 real frames: real US darkens with depth and varies widely, every renderer is too bright and too
uniform in the far field. <b>(c)</b> Liver segmentation on real test frames, trained on 80 real frames alone or
with the 236 generated ones; one marker per seed, bars at the mean, grey band: real-only Dice range.</sub>

| | CUT | physics | physics-refined |
|---|:---:|:---:|:---:|
| deep-field confidence, AUC vs real (0.5 = indistinguishable) | 0.65 | **0.59** | 0.77 |
| frame diversity (real US: 0.074) | **0.064** | 0.039 | 0.009, collapsed |
| far-field bright band, share of generated views | 94 % | **0 %** | **0 %** |
| real-vs-generated classifier on SAM2 features (C2ST AUC) | 1.00 | 1.00 | 1.00 |
| segmentation Dice / NSD@3 mm, real + generated | 0.458 / 0.346 | 0.446 / 0.355 | 0.452 / 0.340 |

Real frames alone reach Dice 0.460 &plusmn; 0.008 and NSD@3 mm 0.333 &plusmn; 0.022 (3 seeds).

**What this says.**

- **Geometry is the solid part.** Pixel-aligned slices, free labels and tilted views all hold up.
- **Appearance is the bottleneck.** No renderer passes as real: a linear probe on SAM2 features separates
  every one from real US perfectly.
  - The learned CUT comes closest to the real speckle and texture statistics, but does not learn the
    depth attenuation: 94 % of its generated views keep a bright far field.
  - The physics model gets the attenuation right but not the texture.
  - The physics-refined hybrid collapses to near-identical frames; only the diversity check shows it.
- **So generated data does not move segmentation yet.** Adding 236 generated frames to 80 real ones changes
  Dice and NSD by less than the seed spread (&plusmn; 0.02), for every renderer. A renderer that passes the
  depth and diversity checks is the step that should change this.

<details>
<summary><b>Protocol and caveats</b></summary>

- **Downstream model.** Binary liver segmentation: a frozen SAM2 (Hiera-S) encoder and a small trained
  convolutional head (BCE + soft Dice, 60 epochs), so the result reflects the data rather than model
  capacity. Training: 40 liver-positive and 40 negative real frames from 10 sweeps, plus the 236
  generated frames. Test: 290 real frames from 5 held-out sweeps (2, 5, 6, 11, 14). NSD@3 mm is the
  primary score because the reference labels are projected from the CBCT through the registration, not
  drawn by hand.
- **Checkpoint selection** uses Dice on the test frames, the same rule for every arm: the comparison is
  fair, the absolute numbers are optimistic.
- **One phantom.** All splits image the same anatomy. The CUT renderers are trained on registered frames
  of all 15 sweeps, and the generated views tilt poses of 9 sweeps, two of them test sweeps. Both favour
  the generated arms, which still do not improve on real-only training.
- **Renderer fidelity (a) is in-sample**: there are no held-out registered pairs. Realism (b) and the table
  are measured on the generated views, which no renderer was trained on.
</details>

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
`scripts/plot_pipeline.py`, `plot_overview.py`, `plot_renderers.py`, `plot_scaleup.py` and
`plot_results.py` (vector PDF + PNG, LaTeX typography), the animations by
`scripts/render_scan_animation.py` and `scripts/render_trailer.py` (Genesis renders offscreen, also on
a CPU; a GPU adds shadows):

```bash
python scripts/render_trailer.py --mesh data/cbct/phantom_surface.stl --real-video robot.mov \
    --cut runs/cut_paired/generator.pt --fps 60 --out docs/assets/trailer          # --scale 2: 4K
```

## Technical details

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
faces onto the CBCT skin, where the real probe was. The fan maps display pixels to probe
millimetres with a pure scale-and-shift, `x = (col - apex_x)·s`, `z = (row - apex_y)·s - r0`.
</details>

<details>
<summary><b>LC2 registration</b></summary>

LC2 (Wein et al.) explains each local US patch as `a·CBCT + b·|∇CBCT| + c` and reports the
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

## Citation

If you use DeepUS-Sim or build on its ideas, please cite it:

```bibtex
@software{zhou2026deepussim,
  author = {Zhou, Shijie},
  title = {{DeepUS-Sim}: Real-to-Sim Robotic Ultrasound from CBCT},
  url = {https://github.com/JerryPlain/DeepUS-Sim},
  year = {2026},
}
```

If you cite it, a ⭐ on this repository would be much appreciated. GitHub's **Cite this repository** button
(from [`CITATION.cff`](CITATION.cff)) gives the same reference in other formats.

## License

DeepUS-Sim is released under the [MIT License](LICENSE). The vendored Franka FR3 model in
[`src/deepussim/sim/assets/franka_fr3`](src/deepussim/sim/assets/franka_fr3) keeps its original
Apache-2.0 license.
