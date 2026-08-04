"""Distributed setup and small timing utilities."""

from __future__ import annotations

import os
import time

import torch
import torch.distributed as dist


def setup() -> tuple[int, int, torch.device]:
    """Create a process group from the environment supplied by ``torchrun``."""
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        backend = "nccl"
    else:
        device = torch.device("cpu")
        backend = "gloo"
    dist.init_process_group(backend=backend, rank=rank, world_size=world_size)
    return rank, world_size, device


def finish() -> None:
    if dist.is_initialized():
        dist.destroy_process_group()


def sync(device: torch.device) -> None:
    """Make timings include queued CUDA work (a no-op on CPU)."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def now(device: torch.device) -> float:
    sync(device)
    return time.perf_counter()
