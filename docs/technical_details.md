# Technical details

This page contains details of the method that are not needed to follow the [README](../README.md). How the results were
measured is described in [evaluation.md](evaluation.md), and how to record data with your own robot in
[collecting_data.md](collecting_data.md).

## Calibration

### Score

The search for the 13 numbers needs a score that tells how well a candidate fits. For one sweep, the score is the
correlation of two quantities: how much darker an echo is than its surroundings in the ultrasound image, and how much the
CBCT differs from its surroundings at the place that the candidate assigns to this echo. The score of a candidate is the
mean over all sweeps that the search uses ([`calib/joint.py`](../src/deepussim/calib/joint.py)).

### Checks

A high score alone does not prove that the calibration is right, so it was checked in three other ways
([`check_calibration.py`](../scripts/check_calibration.py)):

| | as measured by hand | first version of this repository | **calibrated** |
|---|:---:|:---:|:---:|
| **Depth of the probe face below the skin.** The probe touched the phantom, so this should be close to zero. | 100.5 mm | 1.0 mm | **0.5 mm** |
| **LC2**, a similarity of ultrasound and CT (Wein et al.), which the search does not use | 0.11 | 0.23 | **0.27** |
| **Score on other sweeps.** Score on the ten sweeps that the search used / on the five others | | | **0.33 / 0.39** |

The first two checks look fine for the first version of this repository, although all of its images were mirrored. They
are therefore not sufficient on their own. The score of the search separates the two calibrations clearly (0.08 for the
first version and 0.35 for the present one), and the difference can also be seen in the images.

A single wrong number is enough to spoil the result. Without the image delay, the score falls to 0.24. With a probe mount
that is 10 mm too long, it falls to 0.01.

LC2 is used only as a check. When the pose of every single sweep is refined with LC2 afterwards, LC2 rises further, but
the score of the search falls in all 15 sweeps, so the images move away from the anatomy.

The calibration that is used everywhere else comes from all 15 sweeps. The one from ten sweeps differs from it by 0.6 mm
in the image (median, 1.7 mm at most).

### Values for our setup

| | |
|---|---|
| recorded pose | pose of the Franka *hand*, which already lies 103.4 mm in front of the flange and is turned by &minus;45&deg; |
| position of the probe face, relative to the recorded pose | 81.2 mm further along the beam, &minus;3.6 mm and 8.0 mm to the side |
| orientation of the probe, relative to the recorded pose | turned by 133.0&deg; about the beam, tilted by &minus;3.5&deg; and &minus;0.9&deg; |
| correction of the position of the phantom that was measured by hand | moved by 5.7, 1.1 and 3.4 mm, turned by less than 1.6&deg; |
| delay of the images | the time stamp is 0.50 s later than the image |

These values are in [`calib/rig.py`](../src/deepussim/calib/rig.py).

## Outline of the ultrasound image

A convex probe produces a fan-shaped image. The outline of this fan is described by the radius of the transducer's face,
the opening angle and the depth, and it is needed to convert pixels into millimetres. The outline that all networks were
trained with has a small error.

It was fitted by taking the point where the two sides of the image cross as the centre of the fan. Our scanner steers its
outer beams outwards, however, and one side of the probe had no contact in the sweep that was used for the fit. The centre
was therefore found 9 mm beside the true one. [`fit_us_fan.py`](../scripts/fit_us_fan.py) now starts from the arc of the
transducer's face, which is bright in every image, and finds these values:

| | used by the trained networks | corrected |
|---|:---:|:---:|
| radius of the transducer's face | 64.7 mm | 63.2 mm |
| opening angle | 57.1&deg; | 63.3&deg; |
| depth | 93.2 mm | 101.5 mm |

The error has three consequences:

- The simulated images, the labels and all scores leave out about a fifth of the real image, namely its outer left part
  and the lowest centimetre.
- The calibration is not affected. It measures the probe mount from the centre of the fan, so the error is contained in
  the mount. With the correct centre, the probe lies 2.6 and 1.3 mm to the side instead of &minus;3.6 and 8.0 mm.
- The physics model is hardly affected. Its scan lines are 5&deg; off on average, but with the correct ones the anatomy
  correlation is 0.345 instead of 0.353. This was measured on 145 test images, inside both outlines.

The networks have not been trained again since then, so [`configs/us_fan.json`](../configs/us_fan.json) still contains
the outline that they were trained with. To switch to the corrected one,

1. copy `data/calibration/us_fan.json` over `configs/us_fan.json`,
2. run `calibrate_rig.py` and paste the numbers that it prints into `calib/rig.py`,
3. run every later step of the [pipeline](../README.md#pipeline) again, including the training of the networks.

## Renderers

All renderers receive the CBCT in one fixed grey window. A CBCT is not calibrated in Hounsfield units, but one grey value
has to mean the same tissue in every image.

**physics** ([`render/physics.py`](../src/deepussim/render/physics.py)) computes the following along every scan line:

- the loss of signal where there is an air gap between the probe and the skin
- the reflection at an interface, from the step of the acoustic impedance
- the echo of the tissue, from the curve that was measured on the calibrated images
- absorption of 0.5 dB/cm/MHz at 5 MHz on the way in and on the way back, with a gain of 2.85 dB/cm against it
- the shadow behind a reflector, from the transmission that is left
- speckle, as the interference of many small scatterers with the grain of the real images
- logarithmic compression to a range of 50 dB

**CUT** ([`render/cut.py`](../src/deepussim/render/cut.py)) consists of a ResNet generator and a PatchGAN discriminator
and is trained with the PatchNCE loss. We add an L1 loss with a weight of 10 between the output and the real image of the
same pose. Both images are blurred for this loss, because the anatomy has to agree, whereas the speckle cannot. The
training takes 12,000 steps with batches of two images, and the last weights are used.

**physics-refined** is the same network with the same training, but its input is the physics image.

## New views

<p align="center"><img src="assets/scaleup.png" width="100%" alt="A real image, six tilted planes through its contact point in the CBCT, and four simulated views with their liver labels"/></p>

For each of the ten training sweeps, 16 poses are tilted to the side by 8, 16 or 24&deg; in both directions, and each of
these tilts is combined with 12&deg; forwards, 12&deg; backwards or neither. This gives 2,880 views, of which 2,545 lie at
least 90 % inside the CBCT. Poses of one sweep with the same tilt form a tilted sweep. The 16 tilted sweeps whose angles
differ most from the recorded ones are kept, which gives 250 views. They are on average 23&deg; away from the nearest
recorded view ([`generate_trajectories.py`](../scripts/generate_trajectories.py)).

## Liver label

Networks that outline organs automatically are trained on patients, and they do not work on this phantom. TotalSegmentator
called the left half of the liver "heart" and gave the name "liver" to three litres of gel, kidney and spine. The liver
is therefore grown from a few seeds that were placed by hand, with a random walker
([`outline_organ.py`](../scripts/outline_organ.py)). The result is sliced at the pose of every image, and the parts where
the ultrasound shows nothing reliable are removed. This is decided with the confidence map of Karamalis et al.
