<div align="center">

# DeepUS-Sim

**Real-to-Sim Robotic Ultrasound from CBCT**

[![Python](https://img.shields.io/badge/python-3.10%E2%80%933.12-3776AB?logo=python&logoColor=white)](#installation)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org)
[![Genesis](https://img.shields.io/badge/physics-Genesis-6f42c1)](https://github.com/Genesis-Embodied-AI/Genesis)
[![Robot](https://img.shields.io/badge/robot-Franka%20FR3-555555)](https://github.com/google-deepmind/mujoco_menagerie/tree/main/franka_fr3)
[![Tests](https://github.com/JerryPlain/DeepUS-Sim/actions/workflows/tests.yml/badge.svg)](https://github.com/JerryPlain/DeepUS-Sim/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

<a href="docs/assets/trailer.mp4"><img src="docs/assets/trailer.gif" width="100%" alt="A simulated Franka arm repeats a recorded ultrasound sweep on a phantom, next to the real robot. Below, the CBCT cut, two simulated ultrasound images and the real one, all showing the same vessels."/></a>

<sub>Left: a Franka FR3 repeats a recorded sweep in simulation, on the phantom built from its CBCT; the ultrasound plane is drawn where it cuts the body.
Right: the real robot while data is collected (another sweep). Below: what the probe sees at every recorded pose, in the CBCT, in two simulators and in reality.
The networks have never seen this sweep. <a href="docs/assets/trailer.mp4">Full video</a> &middot; <a href="docs/assets/trailer_4k.mp4">4K</a></sub>

**[Scan in your browser](https://jerryplain.github.io/DeepUS-Sim/)** &nbsp;·&nbsp; **[Watch it explained](https://jerryplain.github.io/DeepUS-Sim/#video)** &nbsp;·&nbsp; [Results](#results) &nbsp;·&nbsp; [How it works](#how-it-works) &nbsp;·&nbsp; [Installation](#installation) &nbsp;·&nbsp; [Use it with your own robot](docs/collecting_data.md)

</div>

---

**Why.** A network that reads ultrasound has to learn from images in which somebody has outlined the organs, and every such image costs a sweep and an expert. A cone-beam CT (CBCT) of the
same body shows the organs in 3D and has to be outlined only once.

**The question.** Can one CBCT and a few robot sweeps be turned into labelled ultrasound that shows the right anatomy? And how many real labels is it worth?

**The answer.** The anatomy is right: on sweeps that no network has seen, a simulated image agrees with the real one almost as well as two real images of the same place agree with each other.
It pays off where real labels are scarce. With 4 labelled images, the simulated ones lift the Dice score of a liver segmentation from 0.36 to 0.49; with 80 they add nothing.

DeepUS-Sim finds the place of every recorded ultrasound image in the CBCT, and then simulates ultrasound from angles that were never recorded, each image with its organ label.

1. **Real &rarr; Sim: calibrate.** A robot sweeps an ultrasound probe over a phantom. The recorded images themselves decide how the probe sits on the arm, where the
   phantom lies, and how late the images arrive.
2. **Sim: render, and multiply.** At any pose of the probe, the CBCT is cut and turned into ultrasound: by a physics model, by a trained network, or by both together.
   New views come from tilting the probe where it really touched.
3. **Sim &rarr; Real: test.** On sweeps that no network has seen: do the images show the right anatomy, and do they help to find the liver in real ones?

<p align="center"><img src="docs/assets/pipeline.png" width="100%" alt="Six steps: collect a CBCT and robotic sweeps, calibrate one rig for all sweeps, render ultrasound, tilt the probe at real contact points, check the right image against a wrong one, use the images to train and test on real data"/></p>

## Results

<p align="center"><img src="docs/assets/results.png" width="100%" alt="Anatomy correlation of every renderer on five held-out sweeps, depth attenuation of the new views, and liver segmentation scores"/></p>

<sub><b>(a)</b> Does a simulated image show the anatomy of the real image from the same pose? One dot for each of five held-out sweeps; open dots: compared with another image of the sweep. Grey: a
reference and three controls. <b>(b)</b> How much signal is left deep in the body, for the new views and for real images. <b>(c)</b> Finding the liver in real images, five training runs each;
grey lines: one fixed mask for every image.</sub>

- **The simulated images show the right anatomy.** On 863 images from five sweeps that no network has seen, the best renderer, *physics-refined*, reaches a correlation of **0.54** with the real
  image from the same pose. Showing the nearest image that was ever recorded, the obvious alternative, reaches 0.37. Two real images of the same place, less than 5 mm apart, reach 0.58.
- **Calibration matters more than the network.** With a wrong calibration, the very same network (*CUT*) learns almost nothing of the anatomy: 0.06 instead of 0.39.
- **Physics and learning complement each other.** Physics alone gets 0.35, the network alone 0.39, the network on top of the physics 0.54.
- **They help to find the liver when real labels are few.** A segmentation network that learns from 4 labelled real images gets worse than one fixed mask for every image (Dice 0.36 against 0.42). With 216
  simulated images added, it reaches 0.49. From 20 real images on, the difference is too small to tell; with 80 there is none (0.62 without, 0.62 with).
- **A classifier can still tell them from real ones**, without a mistake. The same classifier also tells one real sweep from another, though less surely (AUC 0.77).

### How many labels are they worth?

<p align="center"><img src="docs/assets/few_labels.png" width="100%" alt="Dice of the liver segmentation over the number of labelled real images, with and without simulated images"/></p>

<sub>Liver segmentation on 81 real images from five sweeps that nothing has learned from. Small dots: ten training runs; both curves of a run learn from the same real images. <b>(a)</b> Two more labelled sweeps are
set aside to pick the moment to stop, as everywhere on this page. <b>(b)</b> No further labels: every network trains for the same number of steps, and its last state counts.</sub>

| labelled real images | real alone | + 216 simulated | gain, with 95 % interval | without the two extra sweeps: real alone | + 216 simulated | gain, with 95 % interval |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **4** | 0.36 | **0.49** | **+0.13** &nbsp;[0.06, 0.21] | 0.22 | **0.48** | **+0.25** &nbsp;[0.17, 0.32] |
| **10** | 0.48 | 0.52 | +0.04 &nbsp;[&minus;0.01, 0.07] | 0.39 | **0.52** | **+0.13** &nbsp;[0.04, 0.17] |
| **20** | 0.54 | 0.55 | +0.01 &nbsp;[&minus;0.03, 0.04] | 0.47 | **0.55** | **+0.08** &nbsp;[0.02, 0.11] |
| **40** | 0.57 | 0.58 | +0.01 &nbsp;[&minus;0.02, 0.04] | 0.52 | **0.58** | **+0.06** &nbsp;[0.01, 0.09] |
| **80** | 0.62 | 0.62 | 0.00 &nbsp;[&minus;0.03, 0.01] | 0.57 | 0.61 | +0.04 &nbsp;[&minus;0.02, 0.06] |

- **Simulated images replace labels, up to a point.** With them, 4 labelled images do as well as 10 without, and as well as 20 when nothing else is labelled.
- **They also steady the training.** A network that sees only a few real images learns them by heart: which images it got, and when it stops, decide the result. With simulated images, the ten runs lie three to seven
  times closer together at 4 images, and the last state is as good as the picked one.
- **They do not replace the variety of real data.** Once there are enough real labels, the network gains nothing more: the images still do not look real, and all of them show the same body.

<details>
<summary><b>All numbers</b></summary>

**Anatomy.** Mean over the five held-out sweeps, with 95 % intervals (bootstrap over blocks of images and over sweeps).

| | with its own real image | with another image of the sweep |
|---|:---:|:---:|
| nearest recorded image (nothing is simulated) | 0.37 &nbsp;[0.24, 0.46] | &minus;0.05 |
| physics, if denser tissue were brighter | 0.04 &nbsp;[&minus;0.08, 0.11] | &minus;0.06 |
| **physics** | 0.35 &nbsp;[0.26, 0.43] | &minus;0.05 |
| CUT, trained without pairs | &minus;0.08 &nbsp;[&minus;0.17, 0.00] | 0.00 |
| CUT, trained on the first calibration | 0.06 &nbsp;[0.00, 0.11] | &minus;0.02 |
| **CUT** | 0.39 &nbsp;[0.31, 0.48] | &minus;0.09 |
| **physics-refined** | **0.54** &nbsp;[0.46, 0.60] | &minus;0.11 |

On the same images, physics-refined is ahead of the nearest recorded image by 0.17 [0.06, 0.29]; on one of the five sweeps the two are level.

**Look of the 250 new views.**

| | physics | CUT | physics-refined | real |
|---|:---:|:---:|:---:|:---:|
| signal deep in the body (confidence) | 0.15 | **0.21** | 0.17 | 0.22 |
| variety from image to image | 0.049 | **0.070** | 0.062 | 0.071 |
| far field brighter than in 95 % of the real images | 4 % | 10 % | 3 % | 5 % |
| speckle: distance to the real statistics | 0.179 | 0.011 | **0.007** | 0.008 |
| told from real by a classifier (AUC, SAM 2 features) | 1.00 | 1.00 | 1.00 | 0.77 |

The last column compares real images with real images: two halves of one set for the speckle, other sweeps for the classifier.

**Finding the liver** in 81 real test images. Mean and standard deviation of five training runs; NSD counts the border within 3 mm.

| trained on | Dice | NSD |
|---|:---:|:---:|
| 80 real images | 0.619 &plusmn; 0.026 | 0.459 &plusmn; 0.033 |
| 80 real + 216 CUT | 0.619 &plusmn; 0.019 | 0.455 &plusmn; 0.023 |
| 80 real + 216 physics | 0.605 &plusmn; 0.015 | 0.437 &plusmn; 0.029 |
| 80 real + 216 physics-refined | 0.615 &plusmn; 0.010 | 0.445 &plusmn; 0.021 |
| 216 CUT alone | 0.401 &plusmn; 0.062 | 0.297 &plusmn; 0.029 |
| 216 physics alone | 0.413 &plusmn; 0.033 | 0.222 &plusmn; 0.018 |
| 216 physics-refined alone | 0.457 &plusmn; 0.015 | 0.294 &plusmn; 0.013 |
| one fixed mask for every image | 0.423 | 0.237 |

</details>

> **Corrected in December 2026.** The first version of this repository placed the recorded images wrongly in the CBCT: the length of the robot's hand was counted twice (10 cm), left and right were
> swapped, and the half second that an image needs to reach the computer was missing. A similarity search on every sweep then hid the error instead of showing it, and the automatic label of the
> liver was not the liver. The calibration, the label, the training pairs, all networks and all numbers on this page are new. The old geometry stays in the repository as a control.

## How it works

### 1 &nbsp; Real &rarr; Sim: every image gets its place in the CBCT

The data: one abdominal phantom, its CBCT (0.81 mm voxels), and 15 sweeps of a Franka FR3 with a convex probe, 6,309 images. The robot knows where its hand is at every moment. It does not know
how the probe sits in the hand, nor how late the images arrive, and a ruler finds the phantom only to a few millimetres. These are 13 numbers, and they hold for all sweeps:

```
p_cbct = T_cbct←world · T_world←hand(t − delay) · T_hand←probe · T_probe←pixel · p_pixel
           phantom       recorded by the robot       mount        fitted fan
          6 numbers       1 number: the delay      6 numbers
```

The images decide. Vessels, gallbladder and stomach stand out from the tissue around them in the CBCT, and in ultrasound they are dark. The search
([`calib/joint.py`](src/deepussim/calib/joint.py)) looks for the 13 numbers with which both lie in the same places, in all sweeps at once. It is a cross-entropy search: draw guesses, keep the
best, draw new ones around them. It starts from every turn about the beam, because a mirrored image still looks like ultrasound: only the anatomy can tell.

<p align="center"><img src="docs/assets/overview.png" width="100%" alt="Two real images from held-out sweeps, the calibrated CBCT cut, the liver label, and the images of the three renderers"/></p>

<sub>Two images from held-out sweeps: (a) the real one; (b) the CBCT, cut at the calibrated pose; (c) the liver label from the CBCT, drawn on the real image; (d)&ndash;(f) the three renderers;
(g) the same contact point with the probe tilted, a view that was never recorded.</sub>

Three checks. The score that the search maximises knows none of them:

| | as measured by hand | first version of this repository | **calibrated** |
|---|:---:|:---:|:---:|
| **Skin.** The probe touched the phantom. How deep in the body does its face lie? | 100.5 mm | 1.0 mm | **0.5 mm** |
| **LC2**, a similarity of ultrasound and CT (Wein et al.) | 0.11 | 0.23 | **0.27** |
| **Unseen sweeps.** The search uses ten sweeps. Its score on them / on the five others | | | **0.33 / 0.39** |

The second column is a warning. Skin and LC2 look fine there, although every image was mirrored. The score of the search tells the two apart (0.08 and 0.35), and so does a look at the images.
One wrong number is enough to lose it: without the delay the score falls to 0.24, with a mount that is 10 mm too long to 0.01.

### 2 &nbsp; Sim: from CBCT to ultrasound

A CBCT shows how much a tissue absorbs X-rays, not how it echoes. There are three ways across:

<p align="center"><img src="docs/assets/renderers.png" width="100%" alt="The six steps of the physics model, the CUT network fed with the CBCT cut, and the same network fed with the physics image, next to the real image"/></p>

- **physics** follows the sound down every scan line: reflection at interfaces, echo of the tissue, absorption, shadow, speckle, log compression. How strongly a tissue echoes cannot be read off a CBCT.
  The usual guess, denser tissue echoes more, is wrong here: the vessels of the phantom are denser *or* less dense than what surrounds them, and always dark. With calibrated images it can be
  measured instead ([`measure_echoes.py`](scripts/measure_echoes.py)). That alone lifts the anatomy score from 0.04 to 0.35.
- **CUT**, [contrastive unpaired translation](https://github.com/taesungp/contrastive-unpaired-translation), learns to turn the CBCT cut into ultrasound. Here it gets pairs: 1,821 real images from
  ten sweeps, each with the cut at its pose, and an L1 loss between the two images.
- **physics-refined** gives the physics image to the same network, which then only has to add what the physics misses.

### 3 &nbsp; Sim: new views, by tilting the probe

Any plane of the CBCT can be cut, but the cut is only useful if a probe could really have been there. So the simulator stays at the recorded contact points and tilts the probe.

<p align="center"><img src="docs/assets/scaleup.png" width="100%" alt="A real image, six tilted planes through its contact point in the CBCT, and four simulated views with their liver labels"/></p>

Sixteen poses of each of the ten training sweeps are tilted by 8, 16 and 24&deg; to either side, and by 12&deg; forwards and backwards: 2,880 views, of which 2,545 lie at least 90 % inside the CBCT.
The 16 tilted sweeps with the newest angles are kept: 250 views, on average 23&deg; from the nearest recorded one. The label comes for free: the liver is outlined once in the CBCT, and cut at the
same pose.

With `--sim`, a Franka FR3 in [Genesis](https://github.com/Genesis-Embodied-AI/Genesis) drives to every pose and presses with 5 N. Only poses that it reaches, in contact, are kept.

### 4 &nbsp; Sim &rarr; Real: two tests

**Is it the right anatomy?** All images of a sweep look alike: bright near the skin, dark far below. Even an image from the wrong place correlates at 0.7 with the real one. So the mean image of the sweep is
taken out first, and only what changes along the sweep is compared: the organs that come and go. An image from the wrong place then scores about 0, and a renderer that draws dark vessels bright
scores below 0 ([`eval/anatomy.py`](src/deepussim/eval/anatomy.py)).

**Does it help?** A small network on top of a frozen [SAM 2](https://github.com/facebookresearch/sam2) encoder learns to find the liver, from 80 real images alone or with 216 simulated ones added. It is
tested on real images of the five held-out sweeps.

<details>
<summary><b>Protocol and caveats</b></summary>

- **Splits.** Sweeps 2, 5, 6, 11 and 14 are held out from everything that learns: the renderers, the measured echoes, the tilted views and the segmentation. The calibration that is used comes from all 15
  sweeps; the one from ten sweeps alone differs from it by 0.6 mm in the image (median, 1.7 mm at most).
- **Segmentation.** 40 real training images with the liver and 40 without, drawn anew for each of five runs; 216 of the 250 new views pass the same rules as the real images. Every head trains for 800
  steps, and the moment to stop is chosen on two training sweeps set aside, never on the test images.
- **Learning curve.** 4, 10, 20, 40 and 80 real images, half of them with the liver, ten runs each. Numbers, runs and both scores were fixed before the first run. The intervals come from a bootstrap over the runs
  and over the five test sweeps; one of these holds 52 of the 81 images.
- **The label** is an outline in the CBCT, grown from hand-placed seeds and checked against the real images, not drawn by a clinician. NSD at 3 mm is the fairer score for a label that is projected.
- **Every renderer was trained once.** The intervals cover images and sweeps, not repeated trainings.
- **One phantom.** All sweeps show the same anatomy. Nothing here says how the renderers do on another body.

</details>

## Installation

```bash
git clone https://github.com/JerryPlain/DeepUS-Sim.git && cd DeepUS-Sim
conda create -n deepussim python=3.11 -y && conda activate deepussim
pip install -e ".[torch,dev]"          # core, calibration, learned renderers, tests
pip install -e ".[sim]"                # optional: Genesis physics (GPU, or CPU via Mesa EGL)
pip install -e ".[rosbag]"             # optional: read ROS 1 bags without ROS
pip install "git+https://github.com/facebookresearch/sam2.git"   # optional: segmentation benchmark
pytest                                 # 63 tests on synthetic data, a minute on a CPU
```

Cutting the CBCT, the physics renderer and the evaluation need only NumPy, SciPy and SimpleITK. For clusters, [`apptainer/`](apptainer) packages the GPU stack
(Genesis, PyTorch, CUDA), and [`slurm/`](slurm) has job templates. `python scripts/check_sim.py` checks that the physics scene runs.

## Data

The recordings are not part of the repository. What to record with your own robot, and what cannot be recovered afterwards, is in [`docs/collecting_data.md`](docs/collecting_data.md).
The scripts expect:

```
data/
├── cbct/
│   ├── CBCT.mhd (+ .raw)        CBCT volume (DICOM-LPS mm)
│   ├── phantom_surface.stl      surface of the phantom (mm, CBCT frame), for the simulated robot
│   └── liver.nrrd               the organ label, made by scripts/outline_organ.py
├── rosbags/scan*.bag            robotic sweeps (ROS 1): /frame_grabber/us_img, /fr3/state/current_pose
└── sequences/scan*.npz          made by scripts/extract_rosbags.py
```

The calibrated rig lives in [`src/deepussim/calib/rig.py`](src/deepussim/calib/rig.py), the fitted fan of the probe in [`configs/us_fan.json`](configs/us_fan.json), and the measured echoes in
[`src/deepussim/render/physics.py`](src/deepussim/render/physics.py). For another rig, these three change.

## Pipeline

Every step is a script with `--help`; the defaults follow the layout above.

```bash
# 1  Real to Sim: where does every image lie in the CBCT? ------------------------------------------------
python scripts/extract_rosbags.py data/rosbags/scan*.bag     # bags -> data/sequences/
python scripts/fit_us_fan.py                                 # -> data/calibration/us_fan.json, for a new probe
python scripts/calibrate_rig.py                              # the 13 numbers -> data/calibration/rig.json  (5 min, GPU)
python scripts/calibrate_rig.py --hold-out scan2 scan5 scan6 scan11 scan14 \
                                --out data/calibration/rig_fit_on_10.json        # the check on unseen sweeps
python scripts/check_calibration.py                          # skin, LC2, structure -> figures/calibration_check.json
python scripts/outline_organ.py                              # seeds -> data/cbct/liver.nrrd
python scripts/build_pairs.py                                # -> data/pairs/cbct  (2,684 pairs)
python scripts/measure_echoes.py                             # -> data/calibration/echo.json
python scripts/build_pairs.py --source physics               # -> data/pairs/physics

# 2  Renderers (about 2.5 h each on an A40) ----------------------------------------------------------------
python scripts/train_renderer.py --out runs/cut
python scripts/train_renderer.py --pairs data/pairs/physics --out runs/physics_refined
python scripts/eval_renderer.py --ckpt "CUT=runs/cut/generator.pt" \
                                --ckpt "physics-refined=runs/physics_refined/generator.pt@data/pairs/physics"

# 3  Sim: new views with labels ------------------------------------------------------------------------------
python scripts/generate_trajectories.py                      # -> data/trajectories/tilt.npz
python scripts/generate_dataset.py --renderer physics-refined --ckpt runs/physics_refined/generator.pt \
                                   --out data/dataset/refined                     # images, poses, masks
python scripts/generate_dataset.py --renderer physics --sim --mesh data/cbct/phantom_surface.stl \
                                   --out data/dataset/physics_sim                 # + contact force

# 4  Sim to Real: does it help? --------------------------------------------------------------------------------
python scripts/render_poses.py --renderer cut --ckpt runs/cut/generator.pt        # -> data/rendered/cut/
python scripts/build_liver_dataset.py real
python scripts/build_liver_dataset.py generated --rendered data/rendered/cut/rendered_us.npz --name gen_cut
python scripts/train_segmentation.py --sam2-ckpt sam2.1_hiera_small.pt --arms A gen_cut             # A: real images only
python scripts/train_segmentation.py --sam2-ckpt sam2.1_hiera_small.pt --arms A gen_physref --n-real 4 10 20 40 80 \
                                     --seeds 0 1 2 3 4 5 6 7 8 9 --out runs/seg_few                 # few labels (1 h, GPU)
python scripts/plot_learning_curve.py                        # -> docs/assets/few_labels.png
```

<details>
<summary><b>The two controls, the other renderers, the realism checks, and the figures</b></summary>

```bash
# controls: without pairs, and with the first calibration of this repository
python scripts/train_renderer.py --lambda-pair 0 --out runs/cut_unpaired
python scripts/build_pairs.py --rig configs/rig_superseded.json --frames-of data/pairs/cbct --out data/pairs/superseded
python scripts/train_renderer.py --pairs data/pairs/superseded --out runs/cut_superseded
python scripts/eval_renderer.py --ckpt "CUT=runs/cut/generator.pt" --ckpt "CUT, unpaired=runs/cut_unpaired/generator.pt" \
    --ckpt "CUT, old calibration=runs/cut_superseded/generator.pt@data/pairs/superseded" \
    --ckpt "physics-refined=runs/physics_refined/generator.pt@data/pairs/physics"

# the other two renderers in the segmentation benchmark, on the same views and masks
python scripts/render_poses.py --renderer physics
python scripts/render_poses.py --renderer physics-refined --ckpt runs/physics_refined/generator.pt
python scripts/build_liver_dataset.py generated --rendered data/rendered/physics/rendered_us.npz \
                                      --name gen_phys --reuse-masks data/liver_seg/gen_cut
python scripts/build_liver_dataset.py generated --rendered data/rendered/physics-refined/rendered_us.npz \
                                      --name gen_physref --reuse-masks data/liver_seg/gen_cut
python scripts/train_segmentation.py --sam2-ckpt sam2.1_hiera_small.pt --arms gen_phys gen_physref
python scripts/train_segmentation.py --sam2-ckpt sam2.1_hiera_small.pt --arms gen_cut gen_phys gen_physref --no-real

# realism of the new views
GEN="--gen cut=data/rendered/cut/rendered_us.npz --gen physics=data/rendered/physics/rendered_us.npz --gen physics-refined=data/rendered/physics-refined/rendered_us.npz"
python scripts/eval_physics_realism.py $GEN
python scripts/eval_c2st.py --sam2-ckpt sam2.1_hiera_small.pt $GEN
python scripts/eval_novel_views.py --rendered data/rendered/physics-refined/rendered_us.npz --out figures/novel_eval/physics-refined

# figures and animations of this page (vector PDF and PNG)
python scripts/plot_pipeline.py --cut runs/cut/generator.pt
python scripts/plot_overview.py --cut runs/cut/generator.pt
python scripts/plot_renderers.py --cut runs/cut/generator.pt
python scripts/plot_scaleup.py
python scripts/plot_results.py
python scripts/render_trailer.py --mesh data/cbct/phantom_surface.stl --real-video robot.mov \
    --ckpt runs/physics_refined/generator.pt --fps 60 --out docs/assets/trailer          # --scale 2: 4K
```

</details>

## Technical details

<details>
<summary><b>The rig, in numbers</b></summary>

The recorded pose is that of the Franka *hand*, which already lies 103.4 mm in front of the flange and is turned by &minus;45&deg;. From there, the face of the probe lies 81.2 mm further along the beam and
&minus;3.6 / 8.0 mm to the side, turned by 133.0&deg; about the beam and tilted by &minus;3.5 and &minus;0.9&deg;. The phantom lies where it was measured, moved by 5.7, 1.1 and 3.4 mm and turned by less than
1.6&deg;. The images are stamped 0.50 s after they were taken. The fan that everything here was made with has a radius of 64.7 mm, an opening of 57.1&deg; and a depth of 93.2 mm.

**This fan is not quite the scanner's.** It was fitted by taking the point where the two sides of the image cross for its centre. Our scanner steers its outer beams outwards, and one side of the probe had no
contact in the sweep used for the fit, so the centre came out 9 mm beside the true one. `scripts/fit_us_fan.py` now starts from the arc of the transducer's face, which is bright in every image, and finds
63.2 mm, 63.3&deg; and 101.5 mm.

- *The calibration is not affected.* It measures the mount from the centre of the fan, so the error sits in the mount: with the right centre, the probe is 2.6 and 1.3 mm to the side instead of &minus;3.6 and 8.0.
- *The physics is not affected either.* Its scan lines are 5&deg; off on average, yet with the right ones the anatomy score hardly moves: 0.345 instead of 0.353, on 145 held-out images inside both outlines.
- *What is lost is the rim.* The simulated images, the labels and all scores leave out a fifth of the true image, on the left and at the bottom.

The networks were not trained again for this, so `configs/us_fan.json` still holds the fan they know. To switch to the right one, copy `data/calibration/us_fan.json` over it, run `calibrate_rig.py`, paste the
numbers it prints into `calib/rig.py`, and run every step after it again.

LC2 is only a check here. Fine-tuning every sweep by LC2 raises LC2 further, but pulls the image off the anatomy: the structure score falls in 15 of 15 sweeps.
</details>

<details>
<summary><b>Renderers</b></summary>

- **physics.** Interface reflection from the impedance step, tissue echo from the measured curve, 0.5 dB/cm/MHz absorption at 5 MHz both ways with a 2.85 dB/cm gain, shadow from the transmission
  that is left, loss under an air gap, speckle as the interference of many small scatterers with the grain of the real images, 50 dB log compression.
- **CUT.** ResNet generator, PatchGAN discriminator and PatchNCE loss, plus an L1 loss (weight 10) to the real image at the same pose, both blurred: the anatomy has to agree, the speckle cannot.
  12,000 steps, batches of two; the last weights are used.
- **physics-refined.** The same network and training, with the physics image as input.
- All of them get the CBCT in one fixed grey window. A CBCT is not calibrated in Hounsfield units, but one grey value has to mean the same tissue everywhere.
</details>

<details>
<summary><b>Labels</b></summary>

Networks for organ outlines are trained on patients. On this phantom, TotalSegmentator called the left half of the liver "heart", and gave the name "liver" to three litres of gel, kidney and spine. So the liver is
grown from a few hand-placed seeds with a random walker ([`outline_organ.py`](scripts/outline_organ.py)). It is cut at the pose of every image and dropped where the ultrasound shows nothing
reliable, by the confidence map of Karamalis et al.
</details>

## Repository structure

```
DeepUS-Sim/
├── src/deepussim/
│   ├── geometry.py        rigid transforms, rotations, quaternions
│   ├── data/              volumes, recorded sweeps, reading ROS bags, dataset records
│   ├── calib/             the search for the 13 numbers (joint.py), the calibrated rig, the fan, skin and echoes
│   ├── reslice.py         cuts of the CBCT and of its labels on the grid of the ultrasound image
│   ├── lc2.py             the LC2 similarity
│   ├── render/            physics model, CUT network and its losses
│   ├── trajectory.py      new views by tilting the probe
│   ├── labels.py          organ masks on the ultrasound
│   ├── eval/              anatomy, realism, confidence maps, segmentation scores
│   ├── sim/               Genesis scene with robot, probe and phantom
│   ├── scaleup.py         writes images, poses, masks and forces as one dataset
│   ├── downstream/        liver segmentation on SAM 2 features
│   └── viz/               figures and image display
├── scripts/               one script per step, see above
├── configs/               fan, liver seeds, the first calibration as a control
├── slurm/  apptainer/     job templates and container for clusters
└── tests/                 63 tests on synthetic data
```

## Limitations

- One phantom, one probe, five test sweeps.
- The outer left and the lowest centimetre of the images are left out: the outline of the image was fitted a little wrong ([the rig, in numbers](#technical-details)).
- The physics model casts hardly any shadow behind bone. The gallbladder comes out bright: in the CBCT, its fluid has the grey value of the gel around the organs.
- Phantom and probe are rigid. Real tissue gives way under the probe and moves with every breath.
- The recordings hold no contact force; the 5 N of the simulated robot are an assumption.
- Tilted views are 23&deg; away from the nearest real one on average. How well their look fits has not been tested against real tilted images.

## Acknowledgements

The FR3 model is from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)
(Apache-2.0, see [`src/deepussim/sim/assets/franka_fr3/LICENSE`](src/deepussim/sim/assets/franka_fr3/LICENSE)).
DeepUS-Sim builds on [Genesis](https://github.com/Genesis-Embodied-AI/Genesis),
[CUT](https://github.com/taesungp/contrastive-unpaired-translation) and
[SAM 2](https://github.com/facebookresearch/sam2), on the LC2 similarity
(Wein et al., MICCAI 2008 and 2013) and on ultrasound confidence maps (Karamalis et al., Medical Image Analysis 2012).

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
