# autodeploy

Push a job to this repo and a GPU server picks it up, runs it, and publishes the results. The server
only makes outgoing HTTPS connections (GitHub, Hugging Face, W&B, PyPI), so there is no tunnel or VPN.

```
you ── git push ──> GitHub <── polls every 2 min ── server (rootless Podman container)
                                                      ├─ metrics ──────────────────> W&B
you <── bin/ad status / logs / pull ── Hugging Face <─┴─ checkpoints, logs, status
```

## Jobs

Every `.toml`, `.py` or `.sh` file directly in `jobs/` is a job. Names starting with `_` are ignored.

**Single file.** Options go in comments, and Python dependencies in the standard inline block. See
[examples/smoke.py](examples/smoke.py).

**File plus folder.** The `.toml` names a folder, whose contents become the working directory. See
[examples/finetune.toml](examples/finetune.toml).

| Option | Default | Meaning |
|---|---|---|
| `run` | required in `.toml` | shell command |
| `folder` | none | folder to run in, relative to the job file |
| `gpus` | 1 | GPUs to reserve; two 1-GPU jobs run side by side |
| `ram_gb` | [by limit](#ram), 16 to 32 per GPU with 3 GPUs | RAM to reserve for the whole job; going over it stops the job |
| `priority` | 0 | higher goes first |
| `retries` | 0 | restarts after a non-zero exit |
| `timeout_hours` | 0 (none) | stop after this long |
| `upload_every_min` | 30 | how often to push new outputs; 0 = only at the end |
| `upload_ignore` | `[]` | patterns in the output folder to skip |
| `[env]` | none | extra environment variables |

The repo describes what should be running:

- **Add** a job: it runs once.
- **Edit** a job file or its folder: the old version is stopped and the new one runs from scratch.
- **Delete** the job file: the job is stopped.

What a job gets:

- `OUTPUT_DIR`: everything written here goes to Hugging Face. It survives retries and restarts, so load
  your last checkpoint from it on startup. Write to a temporary name and rename, so half-written files are
  not uploaded.
- `HF_TOKEN`, `WANDB_API_KEY`, and W&B run settings: `wandb.init()` just works, and a resumed job continues
  the same W&B run. In multi-GPU jobs call it on rank 0 only.
- `NUM_GPUS`, `RAM_GB`, `CUDA_VISIBLE_DEVICES`, `AUTODEPLOY_RUN_ID`, `AUTODEPLOY_ATTEMPT`.
- `SIGTERM` 120 seconds before being killed, so it can save a checkpoint.

## Commands

`bin/ad` needs [uv](https://docs.astral.sh/uv/), and a Hugging Face login for the last three.

```
bin/ad check             validate every job
bin/ad submit NAME       commit the job and push
bin/ad cancel NAME       remove the job and push
bin/ad status            queue, as last reported by the server
bin/ad logs NAME         log (refreshed about every 5 minutes)
bin/ad pull NAME         download outputs
```

Results are in the private Hugging Face repo `<you>/autodeploy-runs`.

## Server setup

Needs Ubuntu 24.04 or similar with a working NVIDIA driver, 570 or newer (RTX PRO 6000 Blackwell needs the open
kernel modules), and Podman 4.6 or newer. Have a Hugging Face token and a W&B API key ready (see
[Security](#security)).

Run everything as a normal user, logged in directly or over SSH, not through `su`:

```bash
# 1. Podman and the code
sudo apt update && sudo apt install -y podman git curl
git clone https://github.com/OWNER/REPO autodeploy
cd autodeploy

# 2. GPU access for containers, and linger (keeps the service running after logout)
sudo ./setup-container-linger.sh

# 3. Settings: RAM limit in GB, 64 to 128 (default 128, see RAM below), and optionally a W&B team
mkdir -p ~/.config/autodeploy
cp server/env.example ~/.config/autodeploy/env
sed -i 's/^AUTODEPLOY_RAM_GB=.*/AUTODEPLOY_RAM_GB=64/' ~/.config/autodeploy/env
echo 'WANDB_ENTITY=your-team' >> ~/.config/autodeploy/env

# 4. Install, then look for "agent up" in the log
cd server
./install.sh https://github.com/OWNER/REPO
journalctl --user -u autodeploy -f
```

`setup-container-linger.sh` installs only NVIDIA's container tools and stops if apt would change anything else,
such as the driver. Run it again after a driver change. Do not use a plain `nvidia-ctk cdi generate`: Podman 4.9
may not be able to read the GPU list it writes ("unresolvable CDI devices").

Without `WANDB_ENTITY`, runs go to your default W&B team. If the key has no access to that team, `wandb.init()`
fails and so does the job.

`install.sh` checks the machine and that each service is reachable from there, builds the image, checks the GPUs,
asks for the two tokens, and starts the service. The repo must be public: the server reads it without a login.

| On the server | |
|---|---|
| Follow the log | `journalctl --user -u autodeploy -f` |
| Stop, with checkpoints | `systemctl --user stop autodeploy` |
| Start | `systemctl --user start autodeploy` |
| Change tokens | `./install.sh --new-tokens` |
| Settings | `~/.config/autodeploy/env` |

After setup, pushed changes to `server/agent.py` are picked up when no job is running. A version that keeps
crashing is dropped in favour of the built-in one. Other files in `server/` need `install.sh` again.

### Without installing: one run command

Instead of steps 3 and 4, [server/start.sh](server/start.sh) runs the same agent in a stock NVIDIA image. There is
no image to build and no service to set up. The server needs the GPU list from step 2.

Put the script in a data folder, and the settings in a file only you can read:

```bash
mkdir -p ~/autodeploy-data
curl -fsSL https://raw.githubusercontent.com/OWNER/REPO/main/server/start.sh -o ~/autodeploy-data/start.sh
chmod +x ~/autodeploy-data/start.sh
(umask 077; cat > ~/autodeploy.env <<'END'
AUTODEPLOY_REPO=https://github.com/OWNER/REPO
HF_TOKEN=...
WANDB_API_KEY=...
END
)
```

Edit `~/autodeploy.env` to fill in the tokens, then run:

```bash
podman run -d --name autodeploy \
  --device nvidia.com/gpu=all \
  --memory 64g --memory-swap 64g --shm-size 32g --pids-limit 100000 \
  --stop-timeout 150 \
  --env-file ~/autodeploy.env \
  -v ~/autodeploy-data:/data \
  --entrypoint /data/start.sh \
  nvcr.io/nvidia/cuda:12.8.1-base-ubuntu24.04
```

With Docker, replace `podman` with `docker`. If Docker does not know the device, use `--gpus all`, which needs
NVIDIA's Docker runtime.

| | |
|---|---|
| Follow the log | `podman logs -f autodeploy` |
| Stop, with checkpoints | `podman stop autodeploy` |
| Start | `podman start autodeploy` |
| Change limits or tokens | `podman stop autodeploy && podman rm autodeploy`, then the run command again |

- The queue, logs, outputs and caches are in `~/autodeploy-data`, so they survive stopping and deleting the
  container. A stopped job runs again from its last checkpoint; a job that saves none starts over.
- Keep `--stop-timeout 150`. Without it, jobs get only 10 seconds to save a checkpoint.
- `--memory` is the RAM limit described below. `AUTODEPLOY_RAM_GB` is read from it, so leave that out.
- A new container installs its packages first, which takes about a minute. Starting a stopped one does not.
- It does not start again after a reboot: run `podman start autodeploy`.
- With Docker, files in the data folder belong to root.
- Do not run this and the installed service for the same repo (see [below](#moving-to-another-server)).

### RAM

Everything autodeploy runs shares one hard limit, `AUTODEPLOY_RAM_GB`, with no swap. It is meant to be 64 to 128
(default 128). Set it below the RAM the machine has, so the system keeps some for itself. To change it, edit
`~/.config/autodeploy/env` and re-run `install.sh`.

8 GB of the limit is kept for the agent and uploads. Jobs reserve from the rest and wait in the queue when it is
used up. A job that does not set `ram_gb` gets this much per GPU it uses:

| Limit | For jobs | Default per GPU, 1-GPU server | Default per GPU, 3-GPU server |
|---|---|---|---|
| 64 GB | 56 GB | 32 GB | 16 GB |
| 96 GB | 88 GB | 48 GB | 24 GB |
| 128 GB | 120 GB | 64 GB | 32 GB |

Lower limits work for testing on a smaller machine, but below 64 only an eighth of the limit is kept for the agent.

`bin/ad status` shows peak and reserved RAM for each run, so you can set `ram_gb` from a real number. The peak
does not include memory pinned by CUDA, which the hard limit may not count either: keep an eye on it if you
offload weights to the CPU.

### Disk space

`AUTODEPLOY_DISK_GB` limits the data folder: runs, outputs and caches. It is off by default. To set it, add
`AUTODEPLOY_DISK_GB=300` to `~/.config/autodeploy/env` and run `systemctl --user restart autodeploy`.

Above 90% of the limit, the agent:

1. deletes finished runs that are already uploaded, oldest first, without waiting for the usual 7 days
2. if that is not enough and nothing is running, clears the package and model caches, which jobs download again
3. holds new jobs in the queue until there is room

This is not a hard limit: a running job is never stopped for it, so one that writes a lot can go over. The
container image and files that jobs write outside the data folder, such as in `/tmp`, are not counted. To enforce a
limit, also put the data folder on a disk or disk image of that size.

### Adding a GPU

Run `sudo ./setup-container-linger.sh`, then `install.sh` again.

### Moving to another server

Run only one server per repo. Two would both run every job and overwrite each other's status on Hugging Face.
Turn off the old one before installing the new one:

```bash
systemctl --user stop autodeploy
rm ~/.config/containers/systemd/autodeploy.container
systemctl --user daemon-reload
```

A new server has no history, so it runs everything in `jobs/` again. `bin/ad cancel NAME` what you do not want rerun.

### Multi-GPU over PCIe

There is no NVLink, so GPUs exchange data over PCIe 4.0 x16 (31.5 GB/s each way at best). Data parallel training
works well if you sync less often: accumulate gradients as `examples/finetune/train.py` does. Avoid splitting
single layers across GPUs. Three is also an awkward number for that, since attention heads rarely divide by 3.

## Security

- Whoever has root on the server can read the tokens, the code, the data and the weights. The container
  protects the server from the jobs, not the jobs from the server's owner. Use tokens made only for this:
  a fine-grained Hugging Face token that can write to `autodeploy-runs` and nothing else (create that
  private repo first), and revoke both tokens when you are done.
- Anyone who can push to this repo can run code on the server. Keep the list of collaborators short.
- The repo is public, so job files and their folders are too. Never commit tokens or private data. Pull requests
  do not run anything until they are merged.

## Limits

- No frozen GPU state: that needs root on the server. Stopping relies on jobs saving checkpoints.
- Jobs cannot `apt install`. Add system packages to `server/Containerfile`.
- Git LFS files and submodules are not fetched. Load big files from Hugging Face.
- Finished runs are deleted from the server 7 days after their upload succeeds, or sooner with a
  [disk limit](#disk-space).

## Tests

```bash
python3 tests/test_agent.py
```
