# Installing without Docker: Apptainer

This guide installs the simulation on a machine without Docker, such as an HPC cluster with Apptainer.
It is the Apptainer counterpart of [`INSTALL_DOCKER.md`](INSTALL_DOCKER.md), step for step.
After step 5, [`README.md`](README.md) reproduces every figure and table.

Only the ultrasound ray tracer (raysim) runs in a container. Isaac Sim, Isaac Lab and the mesh tools are Python
environments on the host, installed exactly as in the Docker guide.

**Contents:** [requirements](#requirements) · [licences](#licences-and-network-access) · [layout](#1-workspace-layout) · [clone](#2-clone) ·
[raysim image](#3-the-raysim-image) · [Python environments](#4-python-environments) ·
[example video](#5-quick-start-the-example-video) · [everything else](#6-every-figure-and-table) ·
[troubleshooting](#7-troubleshooting)

## Requirements

| | needed |
|---|---|
| Apptainer | 1.3 or newer, able to build: `--fakeroot`, or root, or a build node |
| host glibc | 2.35 or newer for Isaac Sim; older hosts use step 4c (`ldd --version`) |
| GPU | NVIDIA RTX, compute capability ≥ 8.6, with a driver for CUDA 12.8 (≥ 570) |
| disk | 44 GB in the workspace, measured; plus pip's download cache in your home directory |
| network | while installing only: PyPI, `pypi.nvidia.com`, GitHub, `developer.download.nvidia.com`, Docker Hub |
| software | git, `ffmpeg`, [`uv`](https://docs.astral.sh/uv/) |

**Tested 2026-11-30** on Ubuntu 24.04, RTX 5090, Apptainer 1.5.5, unprivileged with `--fakeroot`.
A cold install passed steps 2–4. The worker in step 5 started, served the paper's scene and stopped cleanly.
⚠️ The press itself (Isaac Sim) was not launched in that test, so step 5 is untested end to end under Apptainer.

⚠️ **The press and the ultrasound worker must run on the same node.** They talk over one local TCP port (5557).
Nothing else uses the network at run time.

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

As in the Docker guide, plus the Apptainer image under `envs/`. `NVIDIA i4h-workflows` is **not** needed.

```
<workspace>/
├── IsaacLab/                 NVIDIA Isaac Lab, release/3.0.0-beta2, commit ffff603 (unmodified)
├── envs/
│   ├── raysim_femoral.sif    the raysim image (step 3)
│   ├── ubuntu2404.sif        only on hosts with glibc older than 2.35 (step 4c)
│   ├── isaaclab/             Python 3.12: Isaac Sim 6.0.1 + Isaac Lab
│   ├── physics/              Python 3.13: Newton 1.4.0, gmsh
│   └── anatomy/              Python 3.13: trimesh, scipy, matplotlib
└── femoral-sim-calibration/
    └── i4h-phantom/
```

## 2. Clone

```bash
mkdir -p ~/femoral-ws && cd ~/femoral-ws
git clone https://github.com/MRDLab/femoral-sim-calibration.git
git clone https://github.com/isaac-sim/IsaacLab.git
git -C IsaacLab checkout ffff603eafc6b74264a5261cc0183d6a65390d78     # branch release/3.0.0-beta2
```

## 3. The raysim image

`docker/raysim_standalone.def` clones raysim at `de8fe6f`, applies our patch and compiles it with pinned tools.
It is the same recipe as the Docker route (`docker/Dockerfile.raysim-standalone`), step for step.

```bash
# keep Apptainer's temporary files off a small /tmp or home quota (any large local disk will do)
export APPTAINER_TMPDIR=/scratch/$USER/apptainer-tmp APPTAINER_CACHEDIR=/scratch/$USER/apptainer-cache
mkdir -p $APPTAINER_TMPDIR $APPTAINER_CACHEDIR

cd ~/femoral-ws/femoral-sim-calibration/i4h-phantom          # the build reads docker/ relative to here
apptainer build --fakeroot ../../envs/raysim_femoral.sif docker/raysim_standalone.def
apptainer exec --nv ../../envs/raysim_femoral.sif \
  python -c 'import raysim.cuda as rs; print(rs.Materials().get_index("air"))'           # must print 6
```

The build prints `raysim patched: in-place mesh updates present` near its end. The image is 5.7 GB.
On our machine, cloning and building took about 7 minutes. Apptainer's cache then held 4.9 GB.
Drop `--fakeroot` when building as root. Without either, build the `.sif` on another machine and copy it over.

## 4. Python environments

**4a. Check your host's glibc.** Isaac Sim 6.0.1 is published only as Python 3.12 wheels tagged `manylinux_2_35`.
pip installs them only on a host with glibc 2.35 or newer. Check with `ldd --version | head -1`.

| environment | host glibc it needs | its strictest package |
|---|---|---|
| `envs/isaaclab` | ≥ 2.35 | isaacsim 6.0.1.0 |
| `envs/physics` | ≥ 2.28 | warp-lang 1.15.0 |
| `envs/anatomy` | ≥ 2.27 | numpy, scipy, usd-core |

Ubuntu 22.04 (2.35) and 24.04 (2.39) pass. Rocky/RHEL 8 (2.28) and 9 (2.34) fail for `envs/isaaclab` only.
There pip stops with `No matching distribution found for isaacsim==6.0.1.0`. Use 4c for that environment.

**4b. glibc 2.35 or newer.** Identical to [`INSTALL_DOCKER.md`, step 4](INSTALL_DOCKER.md#4-python-environments-isaac-sim-isaac-lab).
On our machine Isaac Sim and Isaac Lab took 17 minutes; the other two environments 15 s.

**4c. glibc older than 2.35: `envs/isaaclab` through an Ubuntu 24.04 image.** The image supplies glibc 2.39 and
system libraries only; the environment itself stays in `envs/isaaclab` on your disk. Same commands as 4b, run inside it:

```bash
cd ~/femoral-ws
apptainer build --fakeroot envs/ubuntu2404.sif femoral-sim-calibration/i4h-phantom/docker/ubuntu2404_python.def
apptainer exec --nv --bind $PWD envs/ubuntu2404.sif bash -c '
  uv venv --python /usr/bin/python3.12 --seed envs/isaaclab && source envs/isaaclab/bin/activate &&
  pip install "isaacsim[all,extscache]==6.0.1.0" --extra-index-url https://pypi.nvidia.com &&
  cd IsaacLab && ./isaaclab.sh --install'
bash femoral-sim-calibration/i4h-phantom/docker/make_container_python.sh envs/isaaclab envs/ubuntu2404.sif
envs/isaaclab/bin/python-in-container -c "import torch; print(torch.cuda.is_available())"     # must print True
```

Build `envs/physics` and `envs/anatomy` on the host, as in 4b. `env.sh` then uses `python-in-container` by itself.
The press runs inside the image and still reaches the raysim worker on 127.0.0.1:5557: Apptainer shares the host network.
⚠️ On such a host never run `envs/isaaclab/bin/python` directly; it needs the image's glibc.

**Tested 2026-11-30** on our machine: image 625 MB, install 11 min, PyTorch sees the GPU, Vulkan sees the GPU.
Every shared library Isaac Sim's plugins link to resolves inside the image exactly as on our host (346 and 346 unresolved
plugin-internal entries, none missing only in the image). ⚠️ Our host has glibc 2.39, so this was not run on an old-glibc host.
⚠️ Isaac Sim itself was not launched in that test (EULA).

Isaac Sim asks you to accept its EULA on first launch; the run scripts cannot answer it. Accept it before step 5.

## 5. Quick start: the example video

Tell the scripts to use Apptainer. Everything else is as in [`INSTALL_DOCKER.md`, step 5](INSTALL_DOCKER.md#5-quick-start-the-example-video).

```bash
cd ~/femoral-ws/femoral-sim-calibration/i4h-phantom
export RAYSIM_RUNTIME=apptainer         # the image defaults to ../../envs/raysim_femoral.sif; override with RAYSIM_SIF
bash run_scripts/example_video.sh
```

A correct run prints `READY ... scene sha f4dcd823e93b`, then the press, then the video path.
Check it against the table in the Docker guide, step 5.

## 6. Every figure and table

Keep `RAYSIM_RUNTIME=apptainer` exported and follow [`README.md`, section 1](README.md#1-reproducing-every-figure-and-table).
Every run script starts and stops the worker through `env.sh`, which picks the runtime.

| variable in `env.sh` | default | meaning |
|---|---|---|
| `RAYSIM_RUNTIME` | `docker` | `docker` or `apptainer` |
| `RAYSIM_SIF` | `<workspace>/envs/raysim_femoral.sif` | the Apptainer image |
| `APPTAINER_BIN` | `apptainer` | the Apptainer executable (e.g. `singularity` on older clusters) |

## 7. Troubleshooting

| message | cause | fix |
|---|---|---|
| `No matching distribution found for isaacsim==6.0.1.0` | host glibc older than 2.35 (or Python not 3.12) | step 4c |
| `Use cmake.version instead of cmake.minimum-version with scikit-build-core >= 0.8` | building NVIDIA's full robotic-ultrasound image: pip fetches scikit-build-core ≥ 1.0.0 (2026-07-06), which rejects raysim | use `docker/raysim_standalone.def`; it pins 0.12.2 |
| `Unknown CMake command "add_holohub_application"` | also NVIDIA's full image: its Holoscan sensor apps, which this project does not use | as above |
| `isaacsim-core 5.1.0.0 requires torch==2.7.0 ...` and similar | pip's warning while building NVIDIA's full image; not itself fatal | as above |
| NVIDIA's guide asks for an RTI licence | RTI Connext DDS, used by NVIDIA's workflow only | skip it; this code never uses DDS |
| `Do you accept the EULA? ... EOF when reading a line` | Isaac Sim's licence prompt in a non-interactive run | accept the EULA first (step 4) |
| `raysim image ... not found (apptainer)` | `RAYSIM_SIF` is wrong, or `apptainer` is not on `PATH` | check both; set `APPTAINER_BIN` if the command is `singularity` |
| `worker not READY after 900 s` | read `out/live_bmode/worker.log`; usually no GPU inside the container | check `apptainer exec --nv <sif> nvidia-smi` |
