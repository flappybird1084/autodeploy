#!/usr/bin/env bash
# One-time root setup for the GPU server (Ubuntu/Debian). Safe to re-run.
#   sudo ./setup-container-linger.sh
# Installs NVIDIA's container tools, lists the GPUs for Podman, and enables linger for the
# user who ran sudo. Stops before installing if apt would touch any other package, such as the driver.
set -euo pipefail

user="${SUDO_USER:-}"
if [ "$(id -u)" -ne 0 ] || [ -z "$user" ] || [ "$user" = root ]; then
  echo "usage, from your normal user: sudo ./setup-container-linger.sh"; exit 1
fi

pkg=nvidia-container-toolkit-base
key=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
list=/etc/apt/sources.list.d/nvidia-container-toolkit.list
base=https://nvidia.github.io/libnvidia-container

driver() { nvidia-smi --query-gpu=driver_version --format=csv,noheader | sort -u; }
before=$(driver)
echo "Driver: $before"

if ! command -v nvidia-ctk >/dev/null; then
  echo "Adding NVIDIA's container tools repo"
  tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
  curl -fsSL "$base/gpgkey" -o "$tmp/key"
  curl -fsSL "$base/stable/deb/nvidia-container-toolkit.list" -o "$tmp/list"
  gpg --batch --yes --dearmor -o "$key" "$tmp/key"
  sed "s#deb https://#deb [signed-by=$key] https://#g" "$tmp/list" > "$list"
  chmod 644 "$key" "$list"
  apt-get update

  plan=$(LC_ALL=C apt-get install -s "$pkg")
  other=$(awk -v p="$pkg" '($1 == "Inst" || $1 == "Remv") && !($1 == "Inst" && $2 == p)' <<<"$plan")
  if [ -n "$other" ]; then
    echo "Stopping, nothing installed: apt would also change these packages:"
    echo "$other"
    exit 1
  fi
  apt-get install -y "$pkg"
fi

echo "Listing GPUs for Podman"
# Podman 4.9 cannot read the newer "additionalGids" field, so leave it out. The env file applies
# the same setting when NVIDIA's own service regenerates /var/run/cdi at boot or after an upgrade.
export NVIDIA_CTK_CDI_GENERATE_FEATURE_FLAGS=no-additional-gids-for-device-nodes
refresh=/etc/nvidia-container-toolkit/nvidia-cdi-refresh.env
mkdir -p /etc/cdi "$(dirname "$refresh")"
touch "$refresh"
sed -i '/^NVIDIA_CTK_CDI_GENERATE_FEATURE_FLAGS=/d' "$refresh"
echo "NVIDIA_CTK_CDI_GENERATE_FEATURE_FLAGS=$NVIDIA_CTK_CDI_GENERATE_FEATURE_FLAGS" >> "$refresh"
nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml
chmod 644 /etc/cdi/nvidia.yaml
systemctl restart nvidia-cdi-refresh.service
if grep -qs additionalGids /etc/cdi/nvidia.yaml /var/run/cdi/nvidia.yaml; then
  echo "The GPU list still has additionalGids, which Podman 4.9 cannot read"; exit 1
fi
devices=$(nvidia-ctk cdi list)
grep -q 'nvidia.com/gpu=all' <<<"$devices" || { echo "nvidia.com/gpu=all is missing:"; echo "$devices"; exit 1; }

echo "Enabling linger for $user"
loginctl enable-linger "$user"
loginctl show-user "$user" -p Linger

after=$(driver)
[ "$before" = "$after" ] || { echo "Warning: driver changed from $before to $after"; exit 1; }
echo "Done. Driver is still $after."
