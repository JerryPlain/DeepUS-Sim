# Collecting data for your own rig

DeepUS-Sim needs one CBCT (or CT) of a phantom and a few robotic ultrasound sweeps over the
same phantom. Some of the information below **cannot be recovered afterwards**, so check it
before the session.

## Before you start

1. **One phantom for both modalities.** It must be echogenic *and* visible in the CBCT; scan and sweep the
   very same object.
2. **Nothing moves.** Do not move or deform the phantom between the CBCT and the robot session,
   do not re-seat the probe in its holder, and do not re-home the robot base.
3. **Which frame does the robot report?** Write down whether a recorded pose is the bare flange, the hand or a tool
   frame. A Franka reports the *hand* frame by default: 103.4 mm beyond the flange and turned by -45 degrees. A mount
   length measured from the flange, added to such a pose, puts the probe ten centimetres deep into the body.
4. **Which side of the image is which side of the probe?** Touch one end of the probe face, see which side of the image
   reacts, and write it down. A mirrored image looks just as plausible.
5. **When was an image taken?** Its stamp usually says when the computer *received* it, on our rig half a second after
   the probe took it. Record images and poses with stamps of one clock, and begin and end every sweep with a quick
   lift-off: it shows the delay.
6. **Freeze the US settings** (depth, gain, frequency, TGC, dynamic range) for the whole
   session, or log them per frame. The fan fit assumes one depth setting.
7. **Write down conventions**: units (m vs. mm), quaternion order (xyzw vs. wxyz), which frame
   the force is expressed in.
8. *Optional:* attach at least four non-coplanar, asymmetric, low-artifact markers (glass or ceramic, not metal)
   *before* the CBCT, as a check of the calibration that does not depend on the images.

## What to record

| Source | Content | Used for |
|---|---|---|
| CBCT | the full DICOM series (not screenshots), covering the phantom | volume, labels, surface mesh |
| US | B-mode frames + stamps; the scanner's pixel spacing (mm/px) | fan fit, calibration, renderer |
| Robot | end-effector pose + stamps, and the name of its frame (joint angles if possible) | the geometric chain |
| Robot | external wrench + stamps, with its frame | force realism (optional) |
| Rig | probe mount and phantom pose in the robot base, measured to a few centimetres | where the calibration starts |
| Probe | CAD / surface mesh of the probe shell | the simulated probe |

## Sweeps that help most

* **Coverage.** Sweep the whole accessible surface, with some overlap between sweeps.
* **Orientation diversity.** Rock and fan the probe (e.g. +-25 deg). As long as it always points the same way, a
  shifted phantom and a shifted probe look the same, and no tilted view can be validated.
* **Lift-offs.** Keep a few frames without contact at the start and end of every sweep: they are
  tagged automatically and serve as negatives.

## Derived assets

1. Load the DICOM series (e.g. in 3D Slicer) and save the volume (`CBCT.mhd` or `.nrrd`).
2. Label the organ you care about on the **same grid** (`liver.nrrd`). Networks such as TotalSegmentator are trained on
   patients: on our phantom, "liver" came out as three litres of filling gel, kidney and spine. Look at the outline in
   every slice, and where it is wrong, place a few seeds and let `scripts/outline_organ.py` find the border.
3. Threshold the phantom body, export the surface model as `phantom_surface.stl` (mm, same frame).

## From the recordings to a calibrated rig

```bash
python scripts/extract_rosbags.py data/rosbags/*.bag       # images, poses, stamps -> data/sequences
python scripts/fit_us_fan.py                               # where the fan lies on the display
cp data/calibration/us_fan.json configs/us_fan.json        # everything after this reads it from there
python scripts/calibrate_rig.py                            # mount, phantom pose, image delay: minutes on a GPU
python scripts/check_calibration.py --rig new=data/calibration/rig.json                                # half a minute
```

`calibrate_rig.py` starts from the measured numbers in `src/deepussim/calib/rig.py` and prints the calibrated ones to
paste there. Before you believe them, hold some sweeps out (`--hold-out`), and *look*: does every border of the CBCT cut
lie on the border in the image? Then measure how strongly your phantom echoes (`scripts/measure_echoes.py`) and put the
values into `src/deepussim/render/physics.py`.
