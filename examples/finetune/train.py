"""Minimal DDP loop showing what a good job does: resume, checkpoint, and stop cleanly."""
import contextlib
import os
import signal
from pathlib import Path

import torch
import torch.distributed as dist
import wandb
from torch.nn.parallel import DistributedDataParallel as DDP

STEPS, SAVE_EVERY = int(os.environ.get("STEPS", "2000")), 500
ACCUM = int(os.environ.get("ACCUM", "4"))
ckpt = Path(os.environ["OUTPUT_DIR"]) / "last.pt"

stop = False


def on_term(*_):
    global stop
    stop = True


signal.signal(signal.SIGTERM, on_term)  # sent 120s before a forced kill

dist.init_process_group("nccl")
rank, local = dist.get_rank(), int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(local)
net = torch.nn.Sequential(torch.nn.Linear(64, 512), torch.nn.GELU(), torch.nn.Linear(512, 64)).cuda()
model, start = DDP(net, device_ids=[local], gradient_as_bucket_view=True), 0
opt = torch.optim.AdamW(model.parameters(), 1e-3)
if ckpt.exists():
    # mmap: ranks share one copy in the page cache instead of each loading the file into RAM
    state = torch.load(ckpt, map_location="cuda", mmap=True)
    net.load_state_dict(state["model"])
    opt.load_state_dict(state["opt"])
    start = state["step"]
    del state
    print(f"rank {rank}: resuming at step {start}")

run = wandb.init() if rank == 0 else None  # only rank 0: the run id is shared


def save(step):
    if rank == 0:
        tmp = ckpt.with_suffix(".tmp")
        torch.save({"model": net.state_dict(), "opt": opt.state_dict(), "step": step}, tmp)
        tmp.replace(ckpt)  # atomic, so an upload never sees half a file


for step in range(start + 1, STEPS + 1):
    opt.zero_grad()
    for micro in range(ACCUM):
        x = torch.randn(256, 64, device="cuda")
        last = micro == ACCUM - 1
        with contextlib.nullcontext() if last else model.no_sync():  # one all-reduce per step
            loss = (model(x) - x.flip(-1)).pow(2).mean()
            (loss / ACCUM).backward()
    opt.step()
    if rank == 0 and step % 20 == 0:
        run.log({"loss": loss.item()}, step=step)
    flag = torch.tensor(int(stop), device="cuda")
    dist.all_reduce(flag)  # every rank stops on the same step
    if step % SAVE_EVERY == 0 or step == STEPS or flag.item():
        save(step)
    if flag.item():
        break

if run:
    run.finish()
dist.destroy_process_group()
