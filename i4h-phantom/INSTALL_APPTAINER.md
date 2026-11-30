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

**RTI Connext DDS is not needed.** NVIDIA's robotic-ultrasound workflow (`i4h-workflows`) uses it for messaging.
NVIDIA's README therefore asks for an RTI licence file and open UDP ports 7400–7401 to multicast `239.255.0.1`.
This code never uses DDS: no file imports `rti`. Skip the RTI registration and leave your firewall unchanged.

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

Identical to [`INSTALL_DOCKER.md`, step 4](INSTALL_DOCKER.md#4-python-environments-isaac-sim-isaac-lab). No container is involved.
On our machine Isaac Sim and Isaac Lab took 17 minutes; the other two environments 15 s.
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
| `Use cmake.version instead of cmake.minimum-version with scikit-build-core >= 0.8` | building NVIDIA's full robotic-ultrasound image: pip fetches scikit-build-core ≥ 1.0.0 (2026-07-06), which rejects raysim | use `docker/raysim_standalone.def`; it pins 0.12.2 |
| `Unknown CMake command "add_holohub_application"` | also NVIDIA's full image: its Holoscan sensor apps, which this project does not use | as above |
| `isaacsim-core 5.1.0.0 requires torch==2.7.0 ...` and similar | pip's warning while building NVIDIA's full image; not itself fatal | as above |
| NVIDIA's guide asks for an RTI licence and firewall ports 7400–7401 | that is RTI Connext DDS, used by NVIDIA's workflow only | skip it; this code never uses DDS |
| `Do you accept the EULA? ... EOF when reading a line` | Isaac Sim's licence prompt in a non-interactive run | accept the EULA first (step 4) |
| `raysim image ... not found (apptainer)` | `RAYSIM_SIF` is wrong, or `apptainer` is not on `PATH` | check both; set `APPTAINER_BIN` if the command is `singularity` |
| `worker not READY after 900 s` | read `out/live_bmode/worker.log`; usually no GPU inside the container | check `apptainer exec --nv <sif> nvidia-smi` |
