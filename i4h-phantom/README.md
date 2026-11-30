# i4h-phantom: the simulation behind the paper

This directory is the code that produced every simulated result, figure, table and video in the paper.
It simulates a probe pressing a femoral leg phantom and renders the ultrasound image live.

- **Tissue:** Newton's Vertex Block Descent (VBD) solver on a tetrahedral leg mesh, inside NVIDIA Isaac Lab.
- **Ultrasound image:** NVIDIA's ray-traced ultrasound simulator (raysim), with one patch of ours.
- **Scene view:** Isaac Sim renders the probe and the cut-open leg.

It builds on NVIDIA's software and sits **beside** it. Nothing is installed inside NVIDIA's repositories.
The only edit to NVIDIA code is a 10-file patch to raysim, applied when the container is built (step 3 of either install guide).

## Installing

| guide | for |
|---|---|
| [`INSTALL_DOCKER.md`](INSTALL_DOCKER.md) | a machine with Docker and the NVIDIA Container Toolkit |
| [`INSTALL_APPTAINER.md`](INSTALL_APPTAINER.md) | a machine without Docker, such as an HPC cluster with Apptainer |

Follow one guide from start to finish; this README holds no install steps. Both end with the example video.
Both list the licences involved: none needs a key or an application.

**Contents:** [installing](#installing) · [every result](#1-reproducing-every-figure-and-table) ·
[not included](#2-what-is-not-included) · [files](#3-files)

## 1. Reproducing every figure and table

Run everything from `i4h-phantom/`, after either install guide.
With Apptainer, keep `RAYSIM_RUNTIME=apptainer` exported, as [`INSTALL_APPTAINER.md`](INSTALL_APPTAINER.md) step 5 sets it.

**1a. Meshes.** The run scripts check every mesh by its sha256 and refuse anything else.

- The V5 anatomy and the V5 leg mesh are in this repository (`out/femoral_v5/`, `out/mesh_leg_v5/`).
- The slab, sensitivity and cast meshes are a release asset. Download it and unpack it here:

```bash
cd ~/femoral-ws/femoral-sim-calibration/i4h-phantom
curl -LO https://github.com/MRDLab/femoral-sim-calibration/releases/download/v1.0/paper-meshes-v1.tar.gz
sha256sum -c paper-meshes-v1.tar.gz.sha256 && tar xzf paper-meshes-v1.tar.gz     # 47 MB; unpacks into out/
```

`run_scripts/build_inputs.sh all` rebuilds the same meshes from the distributed anatomy instead.
⚠️ A rebuilt mesh never has the original's sha256: numpy writes the build time into every `.npz`.
`anatomy_meshing/compare_mesh.py` confirms a rebuild is the same mesh, array by array. We checked this for the 1.5 mm slab.

**1b. Runs.** GPU runs, one at a time. Times are wall clock on our RTX 5090.

| script | produces | time |
|---|---|---|
| `run_scripts/paper_v5_rerun_20261021.sh` | the timed queue: 11 leg settings × 5 repeats, references, sensitivity cases, inversion audit, slab studies → `out/paper_v5/` | 7 days (2026-10-21 to 10-28); `touch out/paper_v5/STOP` stops it cleanly |
| `run_scripts/paper_v5_pictures_20261021.sh` | the three picture runs: plain, cut-away smooth, cut-away element colours → `out/live_bmode/legV5_s2_i35*` | ~5 min |
| `run_scripts/cast_main_20261029.sh`, then `cast_gel_sd_20261029.sh` | the benchtop-cast case: reference and 5 repeats, then gel ±1 SD → `out/paper_cast/` | ~1 h (the reference shares the GPU with the repeats: accuracy only, no timing) |
| `run_scripts/clips_comparison_20261105.sh`, `clips_comparison_cut_20261105.sh`, `clips_compose_computer_time_20261105.sh` | the comparison videos in `clips/` | ~30 min |

`paper_v5_rerun_20261021_order2.sh` is the same queue in the order we finished it (element sizes before the slow references).
Runs on a GPU shared with another process are logged `SHARED` and excluded from the analysis.

**1c. Figures and tables.** Run from `i4h-phantom/` with `$PY_ANATOMY`, in this order. They write to the repository's
`figures/`, `tables/` and `data/`.

```bash
source env.sh
for s in analyze_meshF_repeats headline_numbers analyze_sensitivity audit_slab_inversion audit_leg_inversion \
         fig_leg_vein_vs_artery fig_slab_studies fig_slab_and_sweep make_tables verify_tables; do
  $PY_ANATOMY paper/$s.py || break
done                                            # verify_tables.py must end with "0 failures"
```

| paper | file in `figures/` or table | script |
|---|---|---|
| Fig. 2, Table S5 | `fig_cast_validation.png` | `fig_cast_validation.py` (needs the benchtop record, section 2) |
| Fig. 3, Fig. S6 | `fig_meshF_wallclock_per_frame_top_panel.png`, `fig_meshF_wallclock_residual.png` | `analyze_meshF_repeats.py` |
| Fig. 4 | `fig_leg_vein_vs_artery.png` | `fig_leg_vein_vs_artery.py` |
| Fig. S3 | `fig_slab_and_sweep.png` | `fig_slab_and_sweep.py` |
| Fig. S4, Fig. S5 | `fig_slab_element_size.png`, `fig_slab_timestep_collapse.png` | `fig_slab_studies.py` |
| Fig. S7 | `fig_cast_segmentation_clean_wide.png` | `fig_cast_segmentation.py` (needs the benchtop record) |
| Tables I, III, S1–S4, S6–S8 | `tables/*.tex`, every cell with its source in `tables/values.json` | `make_tables.py`; `verify_tables.py` re-derives every cell |
| abstract and conclusion numbers | `data/headline_numbers.json` | `headline_numbers.py` |
| Section S2: wall clock per solver pass, inverted elements | `data/slab_inversion/`, `data/leg_inversion/`, `data/slab_cost/per_pass.csv` | `audit_slab_inversion.py`, `audit_leg_inversion.py`, `fig_slab_studies.py` |

The `data/` files the supplement cites are not distributed. The scripts above regenerate them from the runs.

## 2. What is not included

- **The benchtop record.** The cast phantom's B-mode frames and lumen measurements are not distributed.
  Fig. 2, Fig. S7 and Table S5 need them (`BENCHTOP_DIR`). Table S5 prints every measured value.
  The measurement code and the operator's picks are included: `analysis/measure_lumen.py` finds the wall echoes on a
  column profile, and `analysis/benchtop_picks.csv` holds the inner-wall pair the operator chose in each frame
  (54 picks: 9 presses × 3 trials × 2 vessels, in image pixels at 22.24 px/mm).
- **Fig. 1, Fig. S1, Fig. S2, Table II.** Fig. 1 is a photo composite and Fig. S2 a drawing, both made by hand.
  Fig. S1 is a TikZ diagram and Table II was written by hand; the paper's LaTeX sources are not distributed.
- **The CAD-to-V5 derivation.** `anatomy_meshing/v4_to_section.py` and `v5_from_v4.py` are included for the record.
  They need the V4 SolidWorks export, which is not distributed. The V5 anatomy they produced is (`out/femoral_v5/`).
- **Raw run outputs.** About 5 GB. The example video and section 1 regenerate them.

📌 **Script versions.** These files are a snapshot of our working repository, trimmed to the paper.
`isaaclab/live_press_bmode.py` has gained options since the leg runs (digest `ae1c95e1f35b`): `--no-self-contact`,
`--self-contact-dx-mm`, `--viewer-eye/target`, `--viewer-cut-*`, and a check that a NaN can never count as settled.
Every new option defaults to the earlier behaviour. Each run log records the digest of the script that produced it.

## 3. Files

| path | what it is |
|---|---|
| `env.sh` | paths, interpreters and the container runtime (`RAYSIM_RUNTIME=docker` or `apptainer`); every run script sources it |
| `materials.py` | the one property table: every tissue's Young's modulus, Poisson ratio and density, with its source |
| `femoral_fem.py`, `closure_ops.py`, `probe_geometry.py`, `v3_section.py`, `snh_force.py`, `repo_paths.py` | shared libraries: the slab mesher, lumen-closure measures, the one probe and gel geometry, the cross-section reader |
| `anatomy_meshing/` | anatomy in, simulator meshes out: leg and slab meshes, sensitivity and cast meshes, the B-mode render set, the gel band |
| `isaaclab/` | the press in Isaac Lab (`live_press_bmode.py`), the slab press (`press_femoral_punch.py`), USD authoring, the cut-away view |
| `raysim_ultrasound/bmode_worker.py` | the live B-mode worker: receives node positions over TCP, warps the render meshes, ray-traces, returns the image |
| `analysis/` | video encoding (`make_live_video_plain.py`, `make_comparison_video.py`, `make_submission_video.py`), cast lumen measurement, cut-face texture |
| `paper/` | every figure and table of the paper and supplement, from the run outputs (`paper_meshes.py` names every input and digest) |
| `run_scripts/` | the exact launchers behind the paper's runs, plus `example_video.sh` and `build_inputs.sh` |
| `docker/` | `raysim_femoral.patch`; `Dockerfile.raysim-standalone` and `raysim_standalone.def` (INSTALL_DOCKER.md step 3a; INSTALL_APPTAINER.md step 3); `Dockerfile.raysim` (the paper's route, INSTALL_DOCKER.md 3b); `ubuntu2404_python.def` and `make_container_python.sh` (hosts with glibc < 2.35, INSTALL_APPTAINER.md 4c) |
| `requirements/` | the package lists of the three environments |
| `out/femoral_v5/` | the V5 anatomy: 11 bodies as OBJ (LPS, mm), cross-sections at s = 6 and 20 mm |
| `out/mesh_leg_v5/` | the V5 leg mesh: 23,688 nodes, 129,783 tetrahedra, sha256 `d14afb0ae307`, as `.npz` and `.usda` |
| `out/cut_texture_meshV5/` | the cut-face texture for the cut-away videos |
