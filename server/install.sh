#!/usr/bin/env bash
# Sets up (or updates) the runner on the GPU server. Run as a normal user, not root.
#   ./install.sh git@github.com:OWNER/REPO.git
# Safe to re-run: existing keys and tokens are kept. Use --new-tokens to replace them.
set -euo pipefail
cd "$(dirname "$0")"

new_tokens=0 repo=""
for arg in "$@"; do
  case "$arg" in
    --new-tokens) new_tokens=1 ;;
    *) repo="$arg" ;;
  esac
done
conf="$HOME/.config/autodeploy"
units="$HOME/.config/containers/systemd"
fail=0
ok()  { echo "  ok    $*"; }
bad() { echo "  FAIL  $*"; fail=1; }

if [ -z "$repo" ] && [ -f "$conf/repo" ]; then repo=$(cat "$conf/repo"); fi
case "$repo" in
  git@github.com:*/*) ;;
  *) echo "usage: ./install.sh git@github.com:OWNER/REPO.git"; exit 1 ;;
esac
slug="${repo#git@github.com:}"; slug="${slug%.git}"

echo "Checking this machine"
if [ "$(id -u)" -eq 0 ]; then bad "run as a normal user, not root"; else ok "not root"; fi
if command -v podman >/dev/null; then
  v=$(podman version --format '{{.Client.Version}}')
  if [ "$(printf '4.6\n%s\n' "$v" | sort -V | head -1)" = 4.6 ]; then ok "podman $v"
  else bad "podman $v is too old, need 4.6+ (Ubuntu 24.04 ships 4.9)"; fi
else bad "podman is not installed"; fi
if grep -q "^$(id -un):" /etc/subuid && grep -q "^$(id -un):" /etc/subgid; then ok "subuid/subgid ranges"
else bad "no subuid/subgid: sudo usermod --add-subuids 100000-165535 --add-subgids 100000-165535 $(id -un)"; fi
if command -v nvidia-smi >/dev/null && nvidia-smi -L >/dev/null 2>&1; then
  ok "driver $(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1), $(nvidia-smi -L | wc -l) GPU(s)"
  while IFS=, read -r idx name width; do
    if [ "${width// /}" = 16 ]; then ok "GPU $idx:$name, PCIe x16"
    else echo "  warn  GPU $idx:$name has PCIe x${width// /}, not x16: check the slot"; fi
  done < <(nvidia-smi --query-gpu=index,name,pcie.link.width.current --format=csv,noheader)
else bad "nvidia-smi does not work (driver missing?)"; fi
if command -v nvidia-ctk >/dev/null && grep -q 'nvidia.com/gpu=all' <<<"$(nvidia-ctk cdi list 2>/dev/null)"; then ok "NVIDIA CDI devices"
else bad "no CDI devices: install nvidia-container-toolkit, then: sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml"; fi
if systemctl --user show-environment >/dev/null 2>&1; then ok "systemd user session"
else bad "no systemd user session: log in directly (ssh or console), not through su/sudo"; fi
if [ "$(loginctl show-user "$(id -un)" -p Linger --value 2>/dev/null)" = yes ] || loginctl enable-linger 2>/dev/null; then ok "keeps running after logout"
else bad "cannot enable linger: sudo loginctl enable-linger $(id -un)"; fi

ram=$(sed -n 's/^AUTODEPLOY_RAM_GB=//p' "$conf/env" 2>/dev/null || true); ram="${ram:-128}"
[[ "$ram" =~ ^[1-9][0-9]*$ ]] || { bad "AUTODEPLOY_RAM_GB must be a whole number"; ram=128; }
avail=$(awk '/^MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
if [ "$avail" -ge "$ram" ]; then ok "RAM limit $ram GB, $avail GB available"
else echo "  warn  RAM limit is $ram GB but only $avail GB is available now: lower AUTODEPLOY_RAM_GB (64 or more)"; fi
if grep -qw memory "/sys/fs/cgroup/user.slice/user-$(id -u).slice/user@$(id -u).service/cgroup.controllers" 2>/dev/null; then ok "RAM limits work for this user"
else bad "memory cgroup is not delegated to this user, so the RAM limit would not apply"; fi

echo "Checking the network"
for url in https://ssh.github.com:443 https://huggingface.co https://api.wandb.ai \
           https://pypi.org/simple/ https://files.pythonhosted.org https://registry-1.docker.io/v2/; do
  # Any HTTP answer except a legal/geo block counts; ssh.github.com only needs to accept TCP.
  if [ "$url" = https://ssh.github.com:443 ]; then
    if timeout 15 bash -c '</dev/tcp/ssh.github.com/443' 2>/dev/null; then ok "$url"; else bad "$url unreachable"; fi
    continue
  fi
  code=$(curl -s -o /dev/null -m 20 -w '%{http_code}' "$url" || true)
  case "$code" in
    000) bad "$url unreachable" ;;
    403|451) bad "$url refuses this location (HTTP $code)" ;;
    *) ok "$url" ;;
  esac
done
if [ "$fail" -ne 0 ]; then echo "Fix the FAIL lines, then run this again."; exit 1; fi

mkdir -p "$conf" "$units"; chmod 700 "$conf"
echo "$repo" > "$conf/repo"

echo "Building the image"
podman build -t localhost/autodeploy:latest -f Containerfile .

echo "Checking GPU access inside a container"
inside=$(podman run --rm --device nvidia.com/gpu=all localhost/autodeploy:latest nvidia-smi -L)
echo "$inside"
if [ "$(wc -l <<<"$inside")" -ne "$(nvidia-smi -L | wc -l)" ]; then
  echo "The container does not see every GPU. Refresh the device list, then run this again:"
  echo "  sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml"
  exit 1
fi

have() { podman secret inspect "$1" >/dev/null 2>&1; }
if ! have autodeploy-deploy-key; then
  if [ ! -f "$conf/deploy_key" ]; then
    podman run --rm -v "$conf:/k:Z" localhost/autodeploy:latest \
      ssh-keygen -q -t ed25519 -N '' -C autodeploy-server -f /k/deploy_key
  fi
  echo
  echo "Add this as a deploy key, with write access OFF, at https://github.com/$slug/settings/keys"
  echo
  cat "$conf/deploy_key.pub"
  echo
  read -rp "Press Enter once it is added "
  podman secret create autodeploy-deploy-key "$conf/deploy_key" >/dev/null
  rm "$conf/deploy_key"
fi
ask() {
  if have "$1"; then
    if [ "$new_tokens" -eq 0 ]; then return; fi
    podman secret rm "$1" >/dev/null
  fi
  local value=""
  while [ -z "$value" ]; do read -rsp "$2 (hidden): " value; echo; done
  printf %s "$value" | podman secret create "$1" - >/dev/null
}
ask autodeploy-hf-token "Hugging Face token"
ask autodeploy-wandb-key "Weights & Biases API key"

if [ ! -f "$conf/env" ]; then cp env.example "$conf/env"; fi
sed -i '/^AUTODEPLOY_REPO=/d' "$conf/env"
echo "AUTODEPLOY_REPO=ssh://git@ssh.github.com:443/$slug.git" >> "$conf/env"

grep -q "^AUTODEPLOY_RAM_GB=" "$conf/env" || echo "AUTODEPLOY_RAM_GB=$ram" >> "$conf/env"
sed "s/@RAM@/$ram/g" autodeploy.container.in > "$units/autodeploy.container"
systemctl --user daemon-reload
systemctl --user restart autodeploy
echo
echo "Running. Watch it with: journalctl --user -u autodeploy -f"
