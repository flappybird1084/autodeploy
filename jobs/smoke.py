# Single-file job: checks GPUs, W&B and checkpoint upload in about a minute.
# autodeploy: gpus = 1
# /// script
# requires-python = ">=3.11"
# dependencies = ["torch>=2.7", "numpy", "wandb"]
# ///
import os
from pathlib import Path

import torch
import wandb

out = Path(os.environ["OUTPUT_DIR"])
run = wandb.init()
print(
    "torch",
    torch.__version__,
    "cuda",
    torch.version.cuda,
    "GPUs",
    torch.cuda.device_count(),
)
assert torch.cuda.device_count() == int(os.environ["NUM_GPUS"])

for i in range(torch.cuda.device_count()):
    print(i, torch.cuda.get_device_name(i))
    x = torch.randn(4096, 4096, device=f"cuda:{i}")
    for step in range(50):
        x = torch.tanh(x @ x.T / 4096)
        run.log({f"gpu{i}/mean_abs": x.abs().mean().item()})

torch.save({"ok": True}, out / "smoke.pt")
run.finish()
# rerun 1
