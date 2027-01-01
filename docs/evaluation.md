# Evaluation

This page describes how the results in the [README](../README.md#results) were measured and contains further tables.
The method is described in the [README](../README.md#method) and in [technical_details.md](technical_details.md).

## Training and test sweeps

Sweeps 2, 5, 6, 11 and 14 are the test sweeps. They were not used by anything that is learned or measured from the
images: the renderers, the measured echoes, the tilted views and the segmentation networks. The only exception is the
calibration, which was computed from all 15 sweeps. A calibration from the ten training sweeps differs from it by 0.6 mm
in the image (median, 1.7 mm at most).

Every renderer was trained once. The confidence intervals below therefore cover the choice of images and sweeps, and they
do not include differences between repeated trainings. All sweeps show the same phantom, so the results do not tell how the
renderers work on another body.

## Anatomy correlation

All images of a sweep are bright near the skin and dark further down. Even an image from the wrong place therefore has a
correlation of 0.7 with the real one. For the anatomy correlation, the mean image of the sweep is subtracted first, so
that only what changes along the sweep is compared ([`eval/anatomy.py`](../src/deepussim/eval/anatomy.py)). An image from
the wrong place then scores about 0, and a renderer that draws dark vessels bright scores below 0.

The table contains the means over the 863 images of the five test sweeps, with 95 % intervals from a bootstrap over blocks
of images and over sweeps. In the second column, each image was compared with a real image from another place in the
sweep. These values should be close to 0.

| | with the real image of the same pose | with another real image of the sweep |
|---|:---:|:---:|
| nearest real image from a training sweep | 0.37 &nbsp;[0.24, 0.46] | &minus;0.05 |
| physics, assuming that denser tissue is brighter | 0.04 &nbsp;[&minus;0.08, 0.11] | &minus;0.06 |
| **physics**, with the measured echo | 0.35 &nbsp;[0.26, 0.43] | &minus;0.05 |
| CUT, without the loss on pairs | &minus;0.08 &nbsp;[&minus;0.17, 0.00] | 0.00 |
| CUT, trained with the calibration of the first version | 0.06 &nbsp;[0.00, 0.11] | &minus;0.02 |
| **CUT** | 0.39 &nbsp;[0.31, 0.48] | &minus;0.09 |
| **physics-refined** | **0.54** &nbsp;[0.46, 0.60] | &minus;0.11 |

On the same images, physics-refined exceeds the nearest real image from a training sweep by 0.17 [0.06, 0.29]. On one of
the five sweeps, the two are about equal. Two real images of the same place, less than 5 mm apart, reach 0.58.

## Appearance of the new views

There are no real images at the poses of the 250 new views. Only their general appearance can therefore be compared with
real images:

| | physics | CUT | physics-refined | real |
|---|:---:|:---:|:---:|:---:|
| signal deep in the body (mean confidence) | 0.15 | **0.21** | 0.17 | 0.22 |
| variety from image to image | 0.049 | **0.070** | 0.062 | 0.071 |
| images whose deep part is brighter than in 95 % of the real images | 4 % | 10 % | 3 % | 5 % |
| distance of the speckle statistics from real images | 0.179 | 0.011 | **0.007** | 0.008 |
| separated from real images by a classifier on SAM 2 features (AUC) | 1.00 | 1.00 | 1.00 | 0.77 |

The last column compares real images with other real images. For the speckle, these are two halves of one set. For the
classifier, they are images of the training sweeps and of the test sweeps.

## Liver segmentation

A small network on top of a frozen [SAM 2](https://github.com/facebookresearch/sam2) encoder learns to find the liver. It
is tested on 81 real images from the test sweeps. The scores are Dice and NSD (*normalized surface distance*), which
counts how much of the border lies within 3 mm of the correct one. NSD is the fairer score here, because the correct
outline is projected from the CBCT and not drawn on the ultrasound image.

### Training with 80 labelled real images

Mean and standard deviation of five training runs:

| trained on | Dice | NSD |
|---|:---:|:---:|
| 80 real images | 0.619 &plusmn; 0.026 | 0.459 &plusmn; 0.033 |
| 80 real + 216 CUT | 0.619 &plusmn; 0.019 | 0.455 &plusmn; 0.023 |
| 80 real + 216 physics | 0.605 &plusmn; 0.015 | 0.437 &plusmn; 0.029 |
| 80 real + 216 physics-refined | 0.615 &plusmn; 0.010 | 0.445 &plusmn; 0.021 |
| 216 CUT | 0.401 &plusmn; 0.062 | 0.297 &plusmn; 0.029 |
| 216 physics | 0.413 &plusmn; 0.033 | 0.222 &plusmn; 0.018 |
| 216 physics-refined | 0.457 &plusmn; 0.015 | 0.294 &plusmn; 0.013 |
| one fixed mask for every image | 0.423 | 0.237 |

Every run draws 40 real training images with the liver and 40 without it. Of the 250 new views, 216 pass the same rules
as the real images. Every segmentation network is trained for 800 steps, and two of the training sweeps are set aside to
choose the best moment to stop. The test images are never used for this choice.

The fixed mask in the last row contains the pixels that show the liver in a certain share of the training images. It
ignores the image to which it is applied. Its score is nevertheless quite high, because all images show the same phantom
from similar places. Only what lies above this score has been learned from the images.

### Learning curve

<p align="center"><img src="assets/few_labels.png" width="100%" alt="Dice score of the liver segmentation over the number of labelled real images, with and without simulated images"/></p>

<sub>Dice score on the test images. The small dots are ten training runs, and both curves of a run use the same real images. The
numbers are in the table in the [README](../README.md#liver-segmentation).</sub>

The curve shows the Dice score for 4, 10, 20, 40 and 80 real images, half
of them with the liver, with ten training runs each. In part (a), the moment to stop is chosen on two more labelled
sweeps, as described above. In part (b), every network is trained for the same number of steps, and its last state is tested. The
numbers of images, the number of runs and both scores were fixed before the first run.

The NSD shows the same pattern with smaller gains. With four labelled images, the simulated ones raise it by 0.05
[0.01, 0.11] in part (a) and by 0.12 [0.08, 0.20] in part (b). With 80 labelled images, it changes by &minus;0.02
[&minus;0.04, 0.01] in part (a) and by 0.01 [&minus;0.03, 0.03] in part (b). The gain is clearly above zero only for four
images in part (a) and for up to ten in part (b). All values are in
[`few_labels.json`](demo/data/few_labels.json).

The 95 % intervals come from a bootstrap over the training runs and over the five test sweeps. One of these sweeps
contains 52 of the 81 images.

The outline of the liver was grown in the CBCT from seeds that were placed by hand. It was checked against the real
images, but it was not drawn by a clinician.

## Commands

These commands are needed in addition to the [pipeline in the README](../README.md#pipeline).

```bash
# control experiments: CUT without the loss on pairs, and CUT with the calibration of the first version
python scripts/train_renderer.py --lambda-pair 0 --out runs/cut_unpaired
python scripts/build_pairs.py --rig configs/rig_superseded.json --frames-of data/pairs/cbct --out data/pairs/superseded
python scripts/train_renderer.py --pairs data/pairs/superseded --out runs/cut_superseded
python scripts/eval_renderer.py --ckpt "CUT=runs/cut/generator.pt" --ckpt "CUT, unpaired=runs/cut_unpaired/generator.pt" \
    --ckpt "CUT, old calibration=runs/cut_superseded/generator.pt@data/pairs/superseded" \
    --ckpt "physics-refined=runs/physics_refined/generator.pt@data/pairs/physics"

# segmentation with the images of physics and physics-refined, on the same views and masks (gen_phys, gen_physref)
python scripts/render_poses.py --renderer physics
python scripts/render_poses.py --renderer physics-refined --ckpt runs/physics_refined/generator.pt
python scripts/build_liver_dataset.py generated --rendered data/rendered/physics/rendered_us.npz \
                                      --name gen_phys --reuse-masks data/liver_seg/gen_cut
python scripts/build_liver_dataset.py generated --rendered data/rendered/physics-refined/rendered_us.npz \
                                      --name gen_physref --reuse-masks data/liver_seg/gen_cut
python scripts/train_segmentation.py --sam2-ckpt sam2.1_hiera_small.pt --arms gen_phys gen_physref
python scripts/train_segmentation.py --sam2-ckpt sam2.1_hiera_small.pt --arms gen_cut gen_phys gen_physref --no-real

# appearance of the new views
GEN="--gen cut=data/rendered/cut/rendered_us.npz --gen physics=data/rendered/physics/rendered_us.npz --gen physics-refined=data/rendered/physics-refined/rendered_us.npz"
python scripts/eval_physics_realism.py $GEN
python scripts/eval_c2st.py --sam2-ckpt sam2.1_hiera_small.pt $GEN
python scripts/eval_novel_views.py --rendered data/rendered/physics-refined/rendered_us.npz --out figures/novel_eval/physics-refined

# figures (vector PDF and PNG) and animation
python scripts/paper_figures/draw.py         # the two large figures of the README, needs lualatex and PyMuPDF
python scripts/plot_learning_curve.py        # the learning curve on this page
python scripts/plot_scaleup.py               # the tilted views in docs/technical_details.md
python scripts/render_trailer.py --mesh data/cbct/phantom_surface.stl --real-video robot.mov \
    --ckpt runs/physics_refined/generator.pt --fps 60 --out docs/assets/trailer          # --scale 2: 4K
```
