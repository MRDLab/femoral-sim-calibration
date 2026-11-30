# Installing with Docker

This guide installs the simulation behind the paper, with Docker, from cloning to the example video.
No Docker (for example an HPC cluster)? Use [`INSTALL_APPTAINER.md`](INSTALL_APPTAINER.md) instead.
After step 5, [`README.md`](README.md) reproduces every figure and table.

**Contents:** [requirements](#requirements) · [licences](#licences-and-network-access) · [layout](#1-workspace-layout) ·
[clone](#2-clone) · [raysim container](#3-the-raysim-container) · [Python environments](#4-python-environments-isaac-sim-isaac-lab) ·
[example video](#5-quick-start-the-example-video)

## Requirements

Tested on one machine. Other configurations may work but are untested.

| | tested | NVIDIA's minimum |
|---|---|---|
| OS | Ubuntu 24.04, x86_64 | Ubuntu 22.04 or 24.04 |
| glibc (`ldd --version`) | 2.39 | 2.35: Isaac Sim 6.0.1 ships only `manylinux_2_35` wheels. Older: [`INSTALL_APPTAINER.md`, step 4c](INSTALL_APPTAINER.md#4-python-environments) |
| GPU | RTX 5090, 32 GB, driver 595.58.03 | RTX GPU, compute capability ≥ 8.6 |
| RAM | 62 GB | 64 GB |
| disk | ~60 GB free: raysim image 16.7 GB, `envs/isaaclab` 30 GB, the rest ~3 GB | |
| software | Docker with the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) (or [Apptainer](INSTALL_APPTAINER.md)), git, `ffmpeg`, [`uv`](https://docs.astral.sh/uv/) | |

## Licences and network access

**No licence key, registration or licence server is needed.** Only Isaac Sim asks you to accept a licence.
Licences below are as each package declares them (checked 2026-11-30).

| software | licence | what you do |
|---|---|---|
| Isaac Sim 6.0.1 (`isaacsim`, from `pypi.nvidia.com`) | NVIDIA proprietary: the [NVIDIA Omniverse License Agreement](https://docs.omniverse.nvidia.com/platform/latest/common/NVIDIA_Omniverse_License_Agreement.html) | accept it on first launch (step 4). Our install needed no key or account |
| CUDA base image `nvidia/cuda:12.8.1-devel-ubuntu24.04` | NVIDIA Deep Learning Container License, printed when the image starts | read it; nothing to apply for |
| Isaac Lab | BSD-3-Clause | nothing |
| raysim (`i4h-sensor-simulation`) and our patch | Apache-2.0 | nothing |
| Newton, Warp, MuJoCo | Apache-2.0 | nothing |
| torch, numpy, scipy, shapely, scikit-image | BSD | nothing |
| cupy, trimesh | MIT | nothing |
| usd-core | Tomorrow Open Source Technology License 1.0 | nothing |
| gmsh | GPL-2.0-or-later | nothing to use it; GPL terms apply if you redistribute it |
| RTI Connext DDS | RTI's own; NVIDIA's `i4h-workflows` asks you to register for one | nothing: this code never uses DDS (no file imports `rti`) |

**Network.** Downloads happen while installing only: PyPI, `pypi.nvidia.com`, GitHub, Docker Hub, `developer.download.nvidia.com`.
At run time the press talks to the ultrasound worker on TCP port 5557, bound to `127.0.0.1`. Both run on one machine.
⚠️ We have not audited what Isaac Sim itself contacts at startup.

## 1. Workspace layout

Every path in this repository is relative to one workspace directory. `env.sh` assumes this layout:

```
<workspace>/
├── i4h-workflows/            optional: NVIDIA Isaac for Healthcare workflows, commit 0a2affb (the paper's image, 3b)
├── IsaacLab/                 NVIDIA Isaac Lab, release/3.0.0-beta2, commit ffff603 (unmodified)
├── envs/
│   ├── isaaclab/             Python 3.12: Isaac Sim 6.0.1 + Isaac Lab      (the press and the scene view)
│   ├── physics/              Python 3.13: Newton 1.4.0, gmsh               (mesh building)
│   └── anatomy/              Python 3.13: trimesh, scipy, matplotlib       (geometry, figures, tables, video)
└── femoral-sim-calibration/  this repository
    └── i4h-phantom/          this directory
```

A different layout works: export `PY_ISAACLAB`, `PY_PHYSICS`, `PY_ANATOMY` or `RAYSIM_IMAGE` before running (`env.sh`).

## 2. Clone

```bash
mkdir -p ~/femoral-ws && cd ~/femoral-ws

git clone https://github.com/MRDLab/femoral-sim-calibration.git

git clone https://github.com/isaac-sim/IsaacLab.git
git -C IsaacLab checkout ffff603eafc6b74264a5261cc0183d6a65390d78     # branch release/3.0.0-beta2
```

## 3. The raysim container

The ultrasound image comes from raysim (`i4h-sensor-simulation`, NVIDIA, Apache-2.0) with one patch of ours.
It runs in a container. **No Docker?** Use Apptainer instead: [`INSTALL_APPTAINER.md`](INSTALL_APPTAINER.md).

**3a. Build the image.** One Dockerfile clones raysim, applies `docker/raysim_femoral.patch` and compiles it.
Every build tool is pinned. Building takes a few minutes and the image is 16.7 GB.

```bash
cd ~/femoral-ws/femoral-sim-calibration/i4h-phantom
docker build -f docker/Dockerfile.raysim-standalone -t i4h_raysim:femoral docker/
docker run --rm --gpus all i4h_raysim:femoral \
  python -c 'import raysim.cuda as rs; print(rs.Materials().get_index("air"))'      # must print 6
```

The patch is against raysim at commit `de8fe6f` (tag `v0.4.0`). The build refuses any other commit.

| file in `ultrasound-raytracing/` | what the patch adds |
|---|---|
| `csrc/core/material.cpp` | an `air` material. A probe not touching the skin then images black, as a real one does |
| `csrc/core/raytracing_ultrasound_simulator.cpp`, `include/.../raytracing_ultrasound_simulator.hpp` | `SimParams.initial_material`: the medium rays start in (the coupling gel) |
| `csrc/core/hitable.cpp`, `csrc/core/world.cpp`, `csrc/cuda/optix_trace.cu`, their headers | update a mesh's vertices in place on the GPU and rebuild the ray-tracing structure (3 ms) |
| `csrc/python/raysim_bindings.cpp` | Python access: `Mesh.set_vertices(_device)`, `set_normals(_device)`, `get_vertices()`, `rebuild_geometry()` |

**3b. The paper's image, for the record.** The paper's runs used raysim inside NVIDIA's robotic-ultrasound image.
That image was built on 2026-07-02 with `./i4h build-container robotic_ultrasound` (i4h-workflows `0a2affb`).
`docker/Dockerfile.raysim` then applied the same patch on top of it.

⚠️ **That route no longer builds (checked 2026-11-30).** NVIDIA's setup installs raysim with pip build isolation.
Pip then fetches the newest scikit-build-core. Version 1.0.0 (2026-07-06) rejects raysim's `pyproject.toml`:
`Use cmake.version instead of cmake.minimum-version with scikit-build-core >= 0.8`. The standalone image pins 0.12.2.

| | paper's image (3b) | standalone image (3a) |
|---|---|---|
| base | `nvidia/cuda:12.8.1-devel-ubuntu24.04` | same |
| raysim | `de8fe6f` + patch, `CMAKE_CUDA_ARCHITECTURES=80`, Release | same |
| Python, numpy, cupy | 3.11.11 (conda), 1.26.4, cupy-cuda12x 13.6.0 | 3.11.15 (uv), 1.26.4, 13.6.0 |
| also installed | Isaac Sim 5.1, Holoscan, pi0, GR00T, lerobot, unpinned | nothing else |
| size | 73.4 GB | 16.7 GB |

The B-mode worker imports only `numpy`, `cupy` and `raysim`. On the paper's image the extra packages were unused.

## 4. Python environments (Isaac Sim, Isaac Lab)

**No edits to Isaac Sim or Isaac Lab.** Both are installed as NVIDIA publishes them, at the versions below.

**4a. Isaac Sim 6.0.1 and Isaac Lab (`envs/isaaclab`).** NVIDIA's guides:
[Isaac Sim pip install](https://docs.isaacsim.omniverse.nvidia.com/latest/installation/install_python.html) ·
[Isaac Lab pip install](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/pip_installation.html).

```bash
cd ~/femoral-ws
uv venv --python 3.12 --seed envs/isaaclab && source envs/isaaclab/bin/activate
pip install "isaacsim[all,extscache]==6.0.1.0" --extra-index-url https://pypi.nvidia.com
cd IsaacLab && ./isaaclab.sh --install && cd ..
deactivate
```

`No matching distribution found for isaacsim==6.0.1.0` means your host's glibc is older than 2.35.
Install `envs/isaaclab` through a container instead: [`INSTALL_APPTAINER.md`, step 4c](INSTALL_APPTAINER.md#4-python-environments).

Then check the result against `requirements/isaaclab-frozen.txt`. These versions matter most:
isaacsim 6.0.1.0 · isaaclab 6.1.14 · isaaclab_contrib 0.4.4 (deformable bodies) · newton 1.2.1 · warp-lang 1.13.0.
Complete NVIDIA's first-run steps for Isaac Sim, as its install guide describes, before running anything here.
Isaac Sim asks you to accept its EULA on first launch. The run scripts are non-interactive and cannot answer.
Accept it yourself first: run Isaac Sim once interactively, or `export OMNI_KIT_ACCEPT_EULA=YES` if you accept its terms.

**4b. The two host environments.** Exact versions, from the environments that produced the paper:

```bash
uv venv --python 3.13 --seed envs/physics && envs/physics/bin/pip install -r femoral-sim-calibration/i4h-phantom/requirements/physics.txt
uv venv --python 3.13 --seed envs/anatomy && envs/anatomy/bin/pip install -r femoral-sim-calibration/i4h-phantom/requirements/anatomy.txt
```

**4c. Check the stack.** Three checks: versions compatible, the collision pipeline steps, cameras work in the same process.

```bash
cd ~/femoral-ws/femoral-sim-calibration/i4h-phantom
source env.sh                                   # warns about any interpreter it cannot find
$PY_ISAACLAB isaaclab/verify_newton_stack.py    # writes out/verify_report.json
```

⚠️ Our `envs/isaaclab` was built in August 2026 and not rebuilt from these commands since.
`requirements/isaaclab-frozen.txt` is its exact package list; a rebuild that differs from it is not the tested stack.
A cold rebuild on 2026-11-30 matched every version above, and torch 2.10.0+cu128.
77 of its 303 packages differed, all unpinned utilities (click, onnx, pytest, numpy 2.3.1 for 2.4.4).

## 5. Quick start: the example video

One live run of the paper's chosen setting, encoded to video. This is the end-to-end test of steps 2 to 4.

```bash
cd ~/femoral-ws/femoral-sim-calibration/i4h-phantom
bash run_scripts/example_video.sh
```

What it does, and what to check:

| step | output | a correct run shows |
|---|---|---|
| 1. rest render set (first run only, ~1 min) | `out/live_render_rest_v5/` | 12 bodies |
| 2. raysim worker | `READY ... scene sha f4dcd823e93b` | exactly that digest: the same anatomy the paper imaged |
| 3. live press | `out/live_bmode/example_s2_i35.{json,log,depths.csv}` | `veto none` at all seven depths; vein ≈ 28 %, artery ≈ 83 % of rest area at 25.4 mm |
| 4. encode | `out/example_video/example_s2_i35_plain_asrun_*fps.mp4` | the paper's video, `clips/final_run/legV5_s2_i35_plain_asrun_18fps.mp4` |

The paper's run read vein 28.27 % and artery 83.40 % at 25.4 mm. A run on a busy GPU can differ by about one point.
The frame rate depends on the GPU and on anything else running on it, so do not compare it with the paper.

The cut-away versions add three flags (`run_scripts/paper_v5_pictures_20261021.sh`, runs `legV5_s2_i35_cuttex` and `_cutsup`).

**Next:** [`README.md`, section 1](README.md#1-reproducing-every-figure-and-table) reproduces every figure and table.
