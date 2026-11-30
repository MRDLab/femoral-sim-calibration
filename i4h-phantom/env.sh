# Paths and interpreters for every script in this directory. Every run script sources this file.
# Override any variable by exporting it before running a script.
#
# Default layout (see INSTALL_DOCKER.md or INSTALL_APPTAINER.md, "Workspace layout"):
#   <workspace>/
#   ├── i4h-workflows/           NVIDIA Isaac for Healthcare workflows (builds the raysim image)
#   ├── IsaacLab/                NVIDIA Isaac Lab, release/3.0.0-beta2 at ffff603
#   ├── envs/isaaclab/           Python 3.12 venv: Isaac Sim 6.0.1 + Isaac Lab
#   ├── envs/physics/            Python 3.13 venv: Newton 1.4.0, gmsh (mesh building)
#   ├── envs/anatomy/            Python 3.13 venv: trimesh, scipy, matplotlib (geometry, figures, video)
#   └── femoral-sim-calibration/ this repository
#       └── i4h-phantom/         this directory

export I4H_PHANTOM="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export REPO_ROOT="$(cd "$I4H_PHANTOM/.." && pwd)"
export WORKSPACE="${WORKSPACE:-$(cd "$REPO_ROOT/.." && pwd)}"

# Each environment's python, or its python-in-container wrapper when one exists. The wrapper is written only on hosts
# whose glibc is too old for that environment's wheels (docker/make_container_python.sh, INSTALL_APPTAINER.md step 4).
_py() { if [ -x "$WORKSPACE/envs/$1/bin/python-in-container" ]; then echo "$WORKSPACE/envs/$1/bin/python-in-container"
        else echo "$WORKSPACE/envs/$1/bin/python"; fi; }
export PY_ISAACLAB="${PY_ISAACLAB:-$(_py isaaclab)}"
export PY_PHYSICS="${PY_PHYSICS:-$(_py physics)}"
export PY_ANATOMY="${PY_ANATOMY:-$(_py anatomy)}"
unset -f _py

# the raysim container (INSTALL_DOCKER.md or INSTALL_APPTAINER.md, step 3)
#   RAYSIM_RUNTIME=docker     the docker image RAYSIM_IMAGE (default)
#   RAYSIM_RUNTIME=apptainer  the Apptainer image RAYSIM_SIF, run with APPTAINER_BIN
export RAYSIM_RUNTIME="${RAYSIM_RUNTIME:-docker}"
export RAYSIM_IMAGE="${RAYSIM_IMAGE:-i4h_raysim:femoral}"
export RAYSIM_SIF="${RAYSIM_SIF:-$WORKSPACE/envs/raysim_femoral.sif}"
export APPTAINER_BIN="${APPTAINER_BIN:-apptainer}"

# Worker control, the same for both runtimes. Run scripts call these, never docker directly.
_RAYSIM_PIDFILE="$I4H_PHANTOM/out/live_bmode/bmode_worker.pid"
raysim_image_check() {      # is the container image present?
  case "$RAYSIM_RUNTIME" in
    docker)    docker image inspect "$RAYSIM_IMAGE" > /dev/null 2>&1 ;;
    apptainer) [ -f "$RAYSIM_SIF" ] && command -v "$APPTAINER_BIN" > /dev/null ;;
    *) echo "!!! env.sh: RAYSIM_RUNTIME=$RAYSIM_RUNTIME is neither docker nor apptainer" >&2; return 1 ;;
  esac
}
raysim_image_name() { if [ "$RAYSIM_RUNTIME" = apptainer ]; then echo "$RAYSIM_SIF"; else echo "$RAYSIM_IMAGE"; fi; }
raysim_worker_log() {       # everything the worker has printed so far
  if [ "$RAYSIM_RUNTIME" = apptainer ]; then cat "$I4H_PHANTOM/out/live_bmode/worker.log" 2> /dev/null
  else docker logs bmode_worker 2>&1; fi
  return 0
}
raysim_worker_stop() {      # stop the worker if it runs; clear its log so a stale READY is never read
  if [ "$RAYSIM_RUNTIME" = apptainer ]; then
    if [ -f "$_RAYSIM_PIDFILE" ]; then
      local p; p=$(cat "$_RAYSIM_PIDFILE")
      if kill "$p" 2> /dev/null; then
        for _i in $(seq 30); do kill -0 "$p" 2> /dev/null || break; sleep 1; done
        kill -9 "$p" 2> /dev/null || true      # already gone: not an error under set -e
      fi
      rm -f "$_RAYSIM_PIDFILE"
    fi
    rm -f "$I4H_PHANTOM/out/live_bmode/worker.log"
  else docker rm -f bmode_worker > /dev/null 2>&1 || true; fi
  return 0
}

# the benchtop phantom record (measurements and B-mode frames); not distributed with this repository
export BENCHTOP_DIR="${BENCHTOP_DIR:-}"

for _v in PY_ISAACLAB PY_PHYSICS PY_ANATOMY; do
  [ -x "${!_v}" ] || echo "!!! env.sh: $_v=${!_v} is not an executable interpreter (set it, or follow INSTALL_DOCKER.md or INSTALL_APPTAINER.md, step 4)" >&2
done
unset _v
