<div align="center">

# DeepUS-Sim

**Real-to-Sim Robotic Ultrasound from CBCT**

[![Python](https://img.shields.io/badge/python-3.10%E2%80%933.12-3776AB?logo=python&logoColor=white)](#installation)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org)
[![Genesis](https://img.shields.io/badge/physics-Genesis-6f42c1)](https://github.com/Genesis-Embodied-AI/Genesis)
[![Robot](https://img.shields.io/badge/robot-Franka%20FR3-555555)](https://github.com/google-deepmind/mujoco_menagerie/tree/main/franka_fr3)
[![Tests](https://github.com/JerryPlain/DeepUS-Sim/actions/workflows/tests.yml/badge.svg)](https://github.com/JerryPlain/DeepUS-Sim/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

<a href="docs/assets/trailer.mp4"><img src="docs/assets/trailer.gif" width="100%" alt="A simulated Franka arm repeats a recorded ultrasound sweep on a model of the phantom, and the real robot is shown beside it. Below them are a slice of the CBCT, two simulated ultrasound images and the real one, which all show the same vessels."/></a>

<sub>Left: a simulated Franka FR3 arm repeats a recorded ultrasound sweep over a model of a human abdomen. Right: the real robot during another sweep. Below: a slice of the
CT volume, two simulated ultrasound images and the real one for every position of the probe. The networks were not trained on this sweep.
<a href="docs/assets/trailer.mp4">Full video</a> &middot; <a href="docs/assets/trailer_4k.mp4">4K</a></sub>

**[Interactive demo](https://jerryplain.github.io/DeepUS-Sim/)** &nbsp;·&nbsp; **[Explained video](https://jerryplain.github.io/DeepUS-Sim/#video)** &nbsp;·&nbsp; [Method](#method) &nbsp;·&nbsp; [Results](#results) &nbsp;·&nbsp; [Installation](#installation) &nbsp;·&nbsp; [Use it with your own robot](docs/collecting_data.md)

</div>

---

A neural network that finds organs in ultrasound images is trained on images in which an expert has outlined the organs.
Such labels are expensive, because every image has to be recorded and outlined separately. In a CT scan, which shows the
same organs in 3D, they have to be outlined only once.

DeepUS-Sim simulates ultrasound images from a CT scan, together with their labels. The data come from a model of a human
abdomen (a *phantom*), which was scanned once with a cone-beam CT (CBCT) and in 15 passes (*sweeps*) with an ultrasound
probe on a robot arm. From both scans, DeepUS-Sim learns what ultrasound looks like. It can then simulate images for probe
positions that were never recorded.

- The simulated images show the right anatomy. On five sweeps that were kept out of the training, the images of the best
  method agree with the real ones almost as well as two real images of the same place agree with each other.
- They help when few labels are available. With four labelled real images, adding simulated ones raises the Dice score of a
  liver segmentation from 0.36 to 0.49 on average. (Dice measures the overlap with the correct outline, and 1 is perfect.)
  With 80 labelled images, there was no measurable improvement.

## Motivation

A CT scan cannot be converted into an ultrasound image directly. It shows how strongly tissue absorbs X-rays, while
ultrasound shows how strongly tissue reflects sound, so an organ that is bright in one can be dark in the other.
Ultrasound images also contain a grainy texture (*speckle*) and shadows behind strong reflectors, which do not appear in
a CT.

A simulator can learn this relation from real ultrasound images, but only if the matching CBCT slice is known for each of
them. The robot arm records where its hand is. How the probe is mounted on the hand and where the phantom lies are known
only roughly, and an error there pairs the images with slices of a different place. DeepUS-Sim therefore fits the geometry
to the real recordings before it simulates anything. Fitting a simulator to real data in this way is known as *real-to-sim*.

## Method

<p align="center"><img src="docs/assets/pipeline.png" width="100%" alt="Pipeline in three parts. a: a CBCT machine scans the phantom, and a robot scans it with an ultrasound probe. Four transformations lead from a pixel of the ultrasound image to the probe, the hand, the robot base and the CBCT. Two of them and a delay are fitted by the calibration. b: a physics model computes an ultrasound image from the CBCT slice, and a network adds what it leaves out. c: new views from a tilted probe, with the liver label from the CBCT, join a few labelled real images in the training of a segmentation network."></p>

<sub>Both scans of the phantom are aligned (a), a slice of the CBCT is turned into an ultrasound image (b), and new views with labels are used as training data (c).</sub>

<details>
<summary>What each part of the figure shows</summary>
<br>

All ultrasound images, slices and numbers are from our recordings; the CBCT machine is drawn in a simplified form.

- **(a)** A CBCT machine scans the phantom once, and a robot scans it 15 times with an ultrasound probe. The orange point is the same place in every picture, a vessel in image 180 of test sweep 11, and its coordinates are given for every step of the chain from the image to the CBCT. The robot records the pose of its hand frame *H*, and the shape of the fan gives the place of a pixel below the probe. The other two transformations (blue) and the delay &delta; of the images are not known. They are 13 numbers, which the calibration chooses so that dark places in the ultrasound images (*D*) fall on places that stand out in the CBCT (*C*).
- **(b)** The physics model computes the borders, the echo of the tissue, the absorption and the speckle from the CBCT slice. How strongly tissue echoes was measured on our training sweeps, because the usual assumption that denser tissue is brighter does not hold here. The network *G* then adds what the physics model leaves out. It is trained on pairs of a physics image and the recorded image of the same place, with a GAN loss, a contrastive loss and the difference of the two images after a blur *k*.
- **(c)** The simulator tilts the probe at a recorded contact point. The liver was outlined once in the CBCT, so every new view has a label (orange). The simulated images are then used together with a few labelled real ones to train a liver segmentation, which is tested on real images.

</details>

The 15 sweeps were recorded with a convex probe on a Franka FR3 arm and contain 6,309 images. The networks are trained on ten
of the sweeps, and the other five are the *test sweeps*.

### (a) Calibration

To build training pairs, we have to know which slice of the CBCT each recorded image shows. Four transformations lead from a
pixel of the ultrasound image to a point in the CBCT:

```math
p_C = {}^{C}T_B \;\, {}^{B}T_H(t-\delta) \;\, {}^{H}T_P \;\, {}^{P}T_I \;\, p_I
```

The table follows one point, a vessel in a test sweep, through the chain:

| Transformation | How it is known | Where the point is afterwards |
|---|---|---|
| (start) | | pixel (602, 493) of the image |
| image to probe | fitted to the fan-shaped outline of the image | (17.8, 0.0, 74.9) mm, seen from the probe |
| probe to hand | **unknown**, 6 numbers: how the probe is mounted | (&minus;18.3, 17.1, 156.3) mm, seen from the hand |
| hand to robot base | recorded by the robot, but the image arrives later by an **unknown** delay &delta; | (538.9, 314.2, 294.8) mm, seen from the base |
| robot base to CBCT | **unknown**, 6 numbers: where the phantom lies | (&minus;12.5, 23.7, &minus;42.4) mm in the CBCT |

The 13 unknown numbers are the same for all sweeps, and they are determined from the images themselves. Vessels, the gallbladder
and the stomach differ from the tissue around them in the CBCT, and in ultrasound they are dark. The calibration searches for the
numbers with which these structures lie at the same places in both ([`calib/joint.py`](src/deepussim/calib/joint.py)). It draws
random candidates, keeps the best ones and draws the next candidates around them, which is called the *cross-entropy method*.
The search starts from all rotations of the probe about its beam, because a mirrored image still looks like a normal ultrasound
image.

As a check, we repeated the calibration with only ten sweeps, and it fitted the other five at least as well. More checks and the
values for our setup are in [docs/technical_details.md](docs/technical_details.md#calibration).

### (b) From a CBCT slice to an ultrasound image

A CBCT slice shows the right organs, but it does not look like an ultrasound image. We compare three methods that convert it,
which we call *renderers*:

- **physics** is a simple acoustic model. It follows the sound along every scan line and computes reflections at tissue borders,
  the echo of the tissue itself, absorption, shadows and speckle.
- **CUT** ([contrastive unpaired translation](https://github.com/taesungp/contrastive-unpaired-translation)) is a published
  method for training a network that translates one kind of image into another without matching pairs. Because the calibration
  provides such pairs, we add a loss that compares each output with the real image of the same pose.
- **physics-refined** combines the two. The images of the physics model look plain, and a network alone can invent structures, for
  example a shadow where there is none. Here the network receives the physics image as its input and only has to add what the model
  misses.

The physics model needs to know how strongly each tissue echoes, and the CBCT does not show this. The usual assumption is that
denser tissue is brighter, but the vessels of our phantom are always dark, whether they are denser or less dense than the tissue
around them. With the calibrated images, the echo of every grey value in the CBCT can be measured instead
([`measure_echoes.py`](scripts/measure_echoes.py)).

### (c) New views with labels

To extend the training data, we need views that were not recorded. Any plane of the CBCT can be sliced, but the slice is only
useful if a real probe could be held there. The simulator therefore stays at the recorded contact points and tilts the probe by up
to 24&deg;. The views whose angles differ most from the recorded ones are kept. They are on average 23&deg; away from the nearest
recorded view.

The liver was outlined once in the CBCT. This outline is sliced at the same pose as the image, so every view comes with its label.
We then train a small segmentation network on top of a frozen [SAM 2](https://github.com/facebookresearch/sam2) image encoder,
with 4 to 80 labelled real images, either alone or together with 216 simulated ones.

The option `--sim` checks whether a robot could take these views. A Franka FR3 in the physics simulator
[Genesis](https://github.com/Genesis-Embodied-AI/Genesis) moves to every pose and presses the probe onto the phantom with 5 N, and
only poses that it reaches in contact are kept.

## Results

<p align="center"><img src="docs/assets/results.png" width="100%" alt="Results in four parts. a: three rounds of the calibration, in which the structures of the CBCT move onto the same structures in the ultrasound image. b: simulated images of four test sweeps next to the recorded ones. c: anatomy correlation, 0.04 for the usual physics model, 0.35 with the measured echo, 0.39 for the network, 0.54 for both, and 0.58 for two real images. d: Dice score over the number of labelled real images; simulated images help most with four."></p>

<sub>The calibration (a), simulated and recorded images (b), their similarity (c), and the liver segmentation (d). The <i>network</i> is called CUT in the text and <i>both</i> is called physics-refined.</sub>

<details>
<summary>What each part of the figure shows</summary>
<br>

- **(a)** Three rounds of the calibration. What stands out in the CBCT is outlined in orange at the place where the guess of that round puts it. On the right, every dot is one guess for one of the 13 numbers.
- **(b)** The image in the middle of four sweeps that were not used for training, simulated by the physics model, by the network alone (CUT) and by both together. In the last row, the round structure should be dark, and the physics model makes it bright.
- **(c)** Correlation with the recorded image after the mean image of the sweep was subtracted. Every dot is one of the five test sweeps, and bars are means. The dotted line is the value for two real images of the same place (0.58).
- **(d)** Dice score of the liver segmentation on real images, ten training runs for each number of labelled real images. The simulated images help most when only four labelled images are available (0.36 against 0.49), and they no longer help with 80.

</details>

### Agreement with real images

A simulated image is compared with the real image from the same position and orientation of the probe. An ordinary correlation
would be misleading, because all images of a sweep are bright near the skin and dark further down, so even an image from the wrong
place reaches 0.7. We therefore subtract the mean image of the sweep first, which leaves only what changes along the sweep, for
example an organ that comes into view ([`eval/anatomy.py`](src/deepussim/eval/anatomy.py)). This *anatomy correlation* is 1 for
identical images and about 0 for images of different places. The table shows it for the 863 images of the five test sweeps.

| Image that is compared with the real one | Anatomy correlation | 95 % interval |
|---|:---:|:---:|
| nearest real image from a training sweep | 0.37 | 0.24 to 0.46 |
| physics, assuming that denser tissue is brighter | 0.04 | &minus;0.08 to 0.11 |
| physics, with the measured echo | 0.35 | 0.26 to 0.43 |
| CUT, without the loss on pairs | &minus;0.08 | &minus;0.17 to 0.00 |
| CUT, trained with the calibration of the first version | 0.06 | 0.00 to 0.11 |
| CUT | 0.39 | 0.31 to 0.48 |
| **physics-refined** | **0.54** | 0.46 to 0.60 |
| second real image of the same place, less than 5 mm away | 0.58 | |

- Measuring the echo raises the value of the physics model from 0.04 to 0.35.
- The network needs matching pairs. Without the loss on pairs, or with a wrong calibration, CUT learns almost nothing about the
  anatomy.
- Physics model and network together give the best value. A simulator should be better than the simplest alternative, which is to show the nearest image from
  another sweep. Physics-refined exceeds this alternative by 0.17 on the same images (95 % interval 0.06 to 0.29), although the two
  are about equal on one of the five sweeps. Its value is close to the 0.58 that two real images of the same place reach.

The simulated images still look different from real ones. A simple classifier separates the two completely, with an area under the
ROC curve (AUC) of 1.00. The same classifier separates real images of the training sweeps from those of the test sweeps with an AUC
of 0.77, where 0.5 would be guessing.

### Liver segmentation

The network is tested on 81 real images from the test sweeps, and every number is the mean of ten training runs. We trained in two
ways. In A, two more labelled sweeps are used to choose when the training stops. In B, no further labels are used, and every network
is tested after the same number of training steps.

| labelled real images | A: real only | A: with simulated | A: gain [95 % interval] | B: real only | B: with simulated | B: gain [95 % interval] |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **4** | 0.36 | **0.49** | **+0.13** &nbsp;[0.06, 0.21] | 0.22 | **0.48** | **+0.25** &nbsp;[0.17, 0.32] |
| **10** | 0.48 | 0.52 | +0.04 &nbsp;[&minus;0.01, 0.07] | 0.39 | **0.52** | **+0.13** &nbsp;[0.04, 0.17] |
| **20** | 0.54 | 0.55 | +0.01 &nbsp;[&minus;0.03, 0.04] | 0.47 | **0.55** | **+0.08** &nbsp;[0.02, 0.11] |
| **40** | 0.57 | 0.58 | +0.01 &nbsp;[&minus;0.02, 0.04] | 0.52 | **0.58** | **+0.06** &nbsp;[0.01, 0.09] |
| **80** | 0.62 | 0.62 | 0.00 &nbsp;[&minus;0.03, 0.01] | 0.57 | 0.61 | +0.04 &nbsp;[&minus;0.02, 0.06] |

With four labelled images, the simulated ones raise the Dice score by 0.13 in A and by 0.25 in B. The gain shrinks with more
labelled images. In A it is clearly above zero only for four of them, and in B for up to 40.

For comparison, one fixed mask that is used for every image already reaches 0.42, because all images show the same phantom from
similar places. A network that learns from four real images alone is worse than this mask. Simulated images also do not replace the
variety of real data, because they still look different and all show the same phantom.

The protocol and further tables are in [docs/evaluation.md](docs/evaluation.md).

## Correction in December 2026

In the first version of this repository, the recorded images were placed wrongly in the CBCT. The length of the robot's
hand was counted twice, which is an error of 10 cm. Left and right were swapped, and the half second that an image needs
to reach the computer was not taken into account. An additional similarity search on every sweep hid these errors, and
the automatic label of the liver did not show the liver.

The calibration, the label, the training pairs, all networks and all numbers in this README have been made again. The old
calibration remains in the repository as a control ([`rig_superseded.json`](configs/rig_superseded.json)).

## Limitations

- There is one phantom, one probe and five test sweeps. The results do not show how well the renderers work on another
  body.
- The simulated images leave out about a fifth of the real image, on the left and at the bottom, because its outline was
  fitted slightly wrong. The networks were trained with this outline, so [`configs/us_fan.json`](configs/us_fan.json)
  still contains it. The corrected values are in
  [docs/technical_details.md](docs/technical_details.md#outline-of-the-ultrasound-image).
- The physics model shows hardly any shadow behind bone. It draws the gallbladder too bright, because its fluid has the
  same grey value in the CBCT as the gel around the organs.
- Phantom and probe are rigid in the simulation, whereas real tissue gives way under the probe and moves with every
  breath.
- The recordings contain no contact force. The 5 N of the simulated robot are an assumption.
- The appearance of the tilted views has not been compared with real images at such angles.
- Every renderer was trained only once. The outline of the liver was checked against the real images, but it was not
  drawn by a clinician.

## Getting started

### Installation

```bash
git clone https://github.com/JerryPlain/DeepUS-Sim.git && cd DeepUS-Sim
conda create -n deepussim python=3.11 -y && conda activate deepussim
pip install -e ".[torch,dev]"          # core, calibration, learned renderers, tests
pip install -e ".[sim]"                # optional: Genesis physics (GPU, or CPU via Mesa EGL)
pip install -e ".[rosbag]"             # optional: read ROS 1 bags without ROS
pip install "git+https://github.com/facebookresearch/sam2.git"   # optional: segmentation benchmark
pytest                                 # 63 tests on synthetic data, a minute on a CPU
```

Slicing the CBCT, the physics renderer and the evaluation need only NumPy, SciPy and SimpleITK.
[`apptainer/`](apptainer) contains a container with the GPU software (Genesis, PyTorch, CUDA), and [`slurm/`](slurm) has
job templates for clusters. `python scripts/check_sim.py` checks that the physics scene runs.

### Data

The recordings and the CBCT of our phantom are not published, and the live simulation in the web demo uses a synthetic
abdomen instead. [docs/collecting_data.md](docs/collecting_data.md) describes how to record data with your own robot. The
scripts expect these files:

```
data/
├── cbct/
│   ├── CBCT.mhd (+ .raw)        CBCT volume (DICOM-LPS mm)
│   ├── phantom_surface.stl      surface of the phantom (mm, CBCT frame), for the simulated robot
│   └── liver.nrrd               the organ label, made by scripts/outline_organ.py
├── rosbags/scan*.bag            robotic sweeps (ROS 1): /frame_grabber/us_img, /fr3/state/current_pose
└── sequences/scan*.npz          made by scripts/extract_rosbags.py
```

For another setup, three files have to be changed. They contain the calibration
([`calib/rig.py`](src/deepussim/calib/rig.py)), the outline of the ultrasound image
([`us_fan.json`](configs/us_fan.json)) and the measured echoes ([`render/physics.py`](src/deepussim/render/physics.py)).

### Pipeline

Every step is a script with the option `--help`. The default values follow the folder layout above.

```bash
# 1  Calibration ---------------------------------------------------------------------------------------------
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

# 3  New views with labels -----------------------------------------------------------------------------------
python scripts/generate_trajectories.py                      # -> data/trajectories/tilt.npz
python scripts/generate_dataset.py --renderer physics-refined --ckpt runs/physics_refined/generator.pt \
                                   --out data/dataset/refined                     # images, poses, masks
python scripts/generate_dataset.py --renderer physics --sim --mesh data/cbct/phantom_surface.stl \
                                   --out data/dataset/physics_sim                 # + contact force

# 4  Liver segmentation on real images -----------------------------------------------------------------------
python scripts/render_poses.py --renderer cut --ckpt runs/cut/generator.pt        # -> data/rendered/cut/
python scripts/build_liver_dataset.py real
python scripts/build_liver_dataset.py generated --rendered data/rendered/cut/rendered_us.npz --name gen_cut
python scripts/train_segmentation.py --sam2-ckpt sam2.1_hiera_small.pt --arms A gen_cut             # A: real images only
python scripts/train_segmentation.py --sam2-ckpt sam2.1_hiera_small.pt --arms A gen_physref --n-real 4 10 20 40 80 \
                                     --seeds 0 1 2 3 4 5 6 7 8 9 --out runs/seg_few                 # few labels (1 h, GPU)
python scripts/plot_learning_curve.py                        # the learning curve in docs/evaluation.md
```

The last training also needs the images of physics-refined, as the split `gen_physref`.
[docs/evaluation.md](docs/evaluation.md#commands) contains the commands for this split, the control experiments, the
realism measurements and the figures.

## Repository structure

```
DeepUS-Sim/
├── src/deepussim/
│   ├── geometry.py        rigid transforms, rotations, quaternions
│   ├── data/              volumes, recorded sweeps, reading ROS bags, dataset records
│   ├── calib/             the search for the 13 numbers (joint.py), the calibrated rig, the fan, skin and echoes
│   ├── reslice.py         slices of the CBCT and of its labels on the grid of the ultrasound image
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
├── docs/                  technical details, evaluation, data collection, web demo
├── slurm/  apptainer/     job templates and container for clusters
└── tests/                 63 tests on synthetic data
```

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

New functionality should come with a unit test on synthetic data (see [`tests/`](tests)), so that the test suite keeps
running without the real scans or a GPU.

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
