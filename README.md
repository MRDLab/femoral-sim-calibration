# Simulating Vein Compressibility for Ultrasound-Guided Femoral Access: Speed, Accuracy, and Phantom Validation

Paper, supplementary material, videos and simulation code for the ISMR 2027 submission.
ISMR is the 2027 International Symposium on Medical Robotics; the paper was submitted through Papercept in November 2026.

A probe presses a simulated femoral leg while a ray tracer renders the ultrasound image of the deforming tissue, live.
The femoral vein compresses far more than the artery, the difference clinicians use to tell them apart.

![Submission video excerpt: the probe presses the cut-open leg; the vein collapses while the artery holds](media/submission_preview.gif)

*From the submission video ([full video, 2 min](clips/submission/ismr2027_submission_video.mp4)). The probe presses the
cut-open leg model. In the live ultrasound image the vein collapses while the artery holds its shape.*

## Videos

| | |
|---|---|
| ![Live run, plain view](media/live_run_plain.gif) | ![Live run, cut-away view](media/live_run_cutaway.gif) |
| **The live run.** ±45° sweep round the limb, then a seven-step press to 25.4 mm. [mp4](clips/final_run/legV5_s2_i35_plain_asrun_18fps.mp4) | **The same run, cut open** at the imaging plane. [mp4](clips/final_run/legV5_s2_i35_cuttex_plain_asrun_13fps.mp4) |

Every clip is in [`clips/`](clips/). Each subfolder's README says what is on screen and what it does not show.

## Contents

| file or folder | contents |
|---|---|
| [`main.pdf`](main.pdf) | the paper: six pages plus references |
| [`supplement.pdf`](supplement.pdf) | the supplementary material: Sections S1–S3, Figs. S1–S7, Tables S1–S9 |
| `figures/` | every figure in the paper and supplement, as 300 dpi PNG |
| `clips/` | the live-run videos (`.mp4`). **The submission video is in `clips/submission/`** |
| [`i4h-phantom/`](i4h-phantom/) | **the simulation code** behind every simulated result, figure, table and video, with install and run instructions |
| `media/` | the animated previews on this page |

## Running the simulation

The code runs beside NVIDIA's [Isaac Sim](https://docs.isaacsim.omniverse.nvidia.com/latest/installation/install_python.html),
[Isaac Lab](https://github.com/isaac-sim/IsaacLab) and the ultrasound ray tracer from
[Isaac for Healthcare](https://github.com/isaac-for-healthcare/i4h-sensor-simulation). You clone Isaac Lab and this
repository side by side, then build one patched ultrasound container. Isaac Sim and Isaac Lab need no edits.

**Install with [`i4h-phantom/INSTALL_DOCKER.md`](i4h-phantom/INSTALL_DOCKER.md)**, or without Docker (HPC clusters) with
[`i4h-phantom/INSTALL_APPTAINER.md`](i4h-phantom/INSTALL_APPTAINER.md). Each runs from cloning to the example video.
[`i4h-phantom/README.md`](i4h-phantom/README.md) then reproduces every figure and table. In short:

```bash
mkdir -p ~/femoral-ws && cd ~/femoral-ws
git clone https://github.com/MRDLab/femoral-sim-calibration.git
# ...clone Isaac Lab, build the container and the Python environments (i4h-phantom/INSTALL_DOCKER.md, steps 2-4), then:
cd femoral-sim-calibration/i4h-phantom
bash run_scripts/example_video.sh        # one live run of the paper's chosen setting, encoded to mp4
```

## What is not here

- **The paper's LaTeX sources.** The paper and supplement are distributed as PDF.
- **The benchtop record.** Frames and measurements of the cast phantom. Table S5 prints every measured value.
- **Raw run outputs** (about 5 GB). The code regenerates them.
