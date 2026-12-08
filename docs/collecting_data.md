# Collecting data for your own rig

DeepUS-Sim needs one CBCT (or CT) of a phantom and a few robotic ultrasound sweeps over the
same phantom. Some of the information below **cannot be recovered afterwards**, so check it
before the session.

## Before you start

1. **One phantom for both modalities.** It must be echogenic *and* visible in the CBCT; scan and sweep the
   very same object.
2. **Fiducials during the CBCT.** If you want a fiducial-based placement, attach at least four
   non-coplanar, asymmetric, low-artifact markers (glass or ceramic, not metal) *before* the CBCT.
3. **Nothing moves.** Do not move or deform the phantom between the CBCT and the robot session,
   do not re-seat the probe in its holder, and do not re-home the robot base.
4. **Time synchronisation.** Every image must be matched to a pose. Record both streams with
   header stamps from one clock (e.g. one ROS master); if that is impossible, add a shared event
   (a quick lift-off) at the start and end of each sweep.
5. **Freeze the US settings** (depth, gain, frequency, TGC, dynamic range) for the whole
   session, or log them per frame. The fan fit assumes one depth setting.
6. **Write down conventions**: units (m vs. mm), quaternion order (xyzw vs. wxyz), which frame
   the pose and the force are expressed in.

## What to record

| Source | Content | Used for |
|---|---|---|
| CBCT | the full DICOM series (not screenshots), covering the phantom | volume, labels, surface mesh |
| US | B-mode frames + stamps; the scanner's pixel spacing (mm/px) | fan fit, registration, renderer |
| Robot | flange pose `T_base<-flange` + stamps (joint angles if possible) | the geometric chain |
| Robot | external wrench + stamps, with its frame | force realism (optional) |
| Rig | probe mount (hand-eye) and the phantom pose in the robot base | calibration constants |
| Probe | CAD / surface mesh of the probe shell | the simulated probe |

## Sweeps that help most

* **Coverage.** Sweep the whole accessible surface, with some overlap between sweeps.
* **Orientation diversity.** Real sweeps that only press straight down limit what novel
  orientations can be validated; add sweeps that rock and fan the probe (e.g. +-25 deg).
* **Lift-offs.** Keep a few frames without contact at the start and end of every sweep: they are
  tagged automatically and serve as negatives.

## Derived assets (3D Slicer)

1. Load the DICOM series and save the volume (e.g. `CBCT.mhd` or `.nrrd`).
2. Run TotalSegmentator on it and export the label map on the **same grid** (`labels.nrrd`) plus
   its colour table.
3. Threshold the phantom body, export the surface model as `phantom_surface.stl` (mm, same frame).
