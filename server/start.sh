#!/usr/bin/env bash
# Runs autodeploy in a stock Ubuntu or Debian based image, with no image to build.
# Put this file in the folder mounted at /data and use it as the entrypoint:
#   docker run ... -v ~/autodeploy-data:/data --entrypoint /data/start.sh nvcr.io/nvidia/cuda:12.8.1-base-ubuntu24.04
# The full command is in the README. Everything worth keeping is in /data, so the container can be
# stopped, started, or deleted and made again.
set -euo pipefail

export AUTODEPLOY_DATA="${AUTODEPLOY_DATA:-/data}"
app=/opt/autodeploy  # in the container, set up again when the container is new
say() { echo "start.sh: $*"; }
die() { say "$*" >&2; exit 1; }

child="" stopping=0
on_stop() {
  stopping=1
  if [ -z "$child" ]; then say "stopped"; exit 0; fi
  kill -TERM "$child" 2>/dev/null || true
}
trap on_stop TERM INT

[ "$(id -u)" -eq 0 ] || die "must run as root inside the container (remove --user)"
grep -q " $AUTODEPLOY_DATA " /proc/mounts || die "nothing is mounted at $AUTODEPLOY_DATA, so data would be lost: add -v FOLDER:$AUTODEPLOY_DATA"
[ -n "${AUTODEPLOY_REPO:-}" ] || die "AUTODEPLOY_REPO is not set"
if [ "${AUTODEPLOY_UPLOADS:-1}" != 0 ] && [ -z "${HF_TOKEN:-}" ]; then die "HF_TOKEN is not set"; fi
if [ -z "${AUTODEPLOY_GPUS:-}" ] && ! nvidia-smi -L; then
  die "no GPU in the container: add --device nvidia.com/gpu=all, or --gpus all on older Docker"
fi

# Two agents on the same folder would corrupt each other's state.
exec 9>"$AUTODEPLOY_DATA/.lock"
flock -n 9 || die "another container is already using this data folder"

# Jobs are scheduled within the container's own memory limit, so --memory is the only place to set it.
if [ -z "${AUTODEPLOY_RAM_GB:-}" ]; then
  total=$(awk '/^MemTotal/ {printf "%.0f", $2 * 1024}' /proc/meminfo)
  limit=$(cat /sys/fs/cgroup/memory.max 2>/dev/null || echo max)
  if [ "$limit" = max ] || [ "$limit" -gt "$total" ]; then
    say "warning: no --memory limit, jobs can use all of the machine's RAM"
    limit=$total
  fi
  AUTODEPLOY_RAM_GB=$(awk -v b="$limit" 'BEGIN {printf "%.1f", b / 2^30}')
  export AUTODEPLOY_RAM_GB
fi

# Some NVIDIA images point these at their own CUDA and Python packages, which breaks the ones jobs bring.
unset LD_LIBRARY_PATH PYTHONPATH PIP_CONSTRAINT
export UV_CACHE_DIR="$AUTODEPLOY_DATA/uv" UV_PYTHON_INSTALL_DIR="$AUTODEPLOY_DATA/uv-python"
export PATH="$app/venv/bin:$app/uv/bin:$PATH"
export GIT_TERMINAL_PROMPT=0

setup() {
  # Same system packages as the Containerfile.
  export DEBIAN_FRONTEND=noninteractive
  dpkg --configure -a  # finishes an install that was cut off
  apt-get update -qq
  apt-get install -y -qq --no-install-recommends \
    build-essential ca-certificates curl ffmpeg git git-lfs libgl1 libglib2.0-0 python3 python3-venv >/dev/null
  rm -rf /var/lib/apt/lists/* "$app"
  mkdir -p "$app"
  python3 -m venv "$app/uv"
  "$app/uv/bin/pip" install -q --disable-pip-version-check --no-cache-dir "uv>=0.8"
  uv venv -q --python 3.12 "$app/venv"
  uv pip install -q --python "$app/venv" "huggingface_hub>=1.0,<2"
  git clone -q --depth 1 --branch "${AUTODEPLOY_BRANCH:-main}" "$AUTODEPLOY_REPO" "$app/src"
  cp "$app/src/server/agent.py" "$app/src/server/entrypoint.sh" "$app/"
  rm -rf "$app/src"
  touch "$app/ready"
}
if [ ! -f "$app/ready" ]; then
  say "new container, installing packages (a few minutes at most)"
  setup
fi

# The agent exits after updating itself, so start it again until the container is stopped.
while [ "$stopping" -eq 0 ]; do
  bash "$app/entrypoint.sh" 9>&- &
  child=$!
  # A stop signal interrupts wait, so keep waiting while the agent lets jobs save their checkpoints.
  code=0
  while kill -0 "$child" 2>/dev/null; do code=0; wait "$child" || code=$?; done
  child=""
  [ "$stopping" -eq 0 ] || break
  say "agent exited with code $code, restarting in 10 seconds"
  sleep 10 & wait $! || true
done
say "stopped"
