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
| `ram_gb` | 32 per GPU | RAM to reserve for the whole job; going over it stops the job |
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

Needs, installed once with sudo:

- NVIDIA driver 570 or newer (RTX PRO 6000 Blackwell needs the open kernel modules)
- Podman 4.6 or newer (Ubuntu 24.04 has 4.9)
- `nvidia-container-toolkit`, then `sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml`.
  Repeat this after a driver upgrade.
- `sudo loginctl enable-linger <user>`

Then copy the `server/` folder over and run, as a normal user:

```bash
./install.sh https://github.com/OWNER/REPO
```

It checks the machine and that each service is reachable from there, builds the image, checks the GPUs,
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

### RAM

Everything autodeploy runs shares one hard limit, `AUTODEPLOY_RAM_GB` (default 128), with no swap. To change
it, edit `~/.config/autodeploy/env` and re-run `install.sh`. 8 GB is kept for the agent and uploads; jobs
reserve from the rest and wait in the queue when it is used up. With 3 GPUs the default is 32 GB per GPU.
At a limit of 64 it is 16 GB per GPU.

`bin/ad status` shows peak and reserved RAM for each run, so you can set `ram_gb` from a real number. The peak
does not include memory pinned by CUDA, which the hard limit may not count either: keep an eye on it if you
offload weights to the CPU.

### Adding a GPU

Run `sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml`, then `install.sh` again.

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
- Finished runs are deleted from the server 7 days after their upload succeeds.

## Tests

```bash
python3 tests/test_agent.py
```
