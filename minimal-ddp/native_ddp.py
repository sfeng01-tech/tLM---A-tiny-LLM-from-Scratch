"""Benchmark the repository's tLM using PyTorch's native DDP reducer."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

# torchrun executes this file with minimal-ddp/ first on sys.path; add the repo.
REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

try:  # Supports direct execution by torchrun from this hyphenated directory.
    from .comms import finish, now, setup
except ImportError:
    from comms import finish, now, setup
from model.gpt import GPT
from utilities.config import context, vocab_size


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8, help="Per-rank batch size.")
    parser.add_argument("--sequence-length", type=int, default=context)
    parser.add_argument("--bucket-cap-mb", type=int, default=25)
    parser.add_argument("--static-graph", action="store_true")
    parser.add_argument("--gradient-as-bucket-view", action="store_true")
    parser.add_argument("--find-unused-parameters", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("minimal-ddp/native_results.csv"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 1 <= args.sequence_length <= context:
        raise ValueError(f"--sequence-length must be in [1, {context}]")
    rank, world_size, device = setup()
    try:
        torch.manual_seed(1234)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(1234)
        base_model = GPT().to(device)
        ddp_options = {
            "bucket_cap_mb": args.bucket_cap_mb,
            "static_graph": args.static_graph,
            "gradient_as_bucket_view": args.gradient_as_bucket_view,
            "find_unused_parameters": args.find_unused_parameters,
        }
        if device.type == "cuda":
            ddp_options["device_ids"] = [device.index]
            ddp_options["output_device"] = device.index
        model = DistributedDataParallel(base_model, **ddp_options)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        generator = torch.Generator(device=device).manual_seed(10_000 + rank)
        inputs = torch.randint(vocab_size, (args.batch_size, args.sequence_length), generator=generator, device=device)
        targets = torch.randint(vocab_size, (args.batch_size, args.sequence_length), generator=generator, device=device)
        timings: list[float] = []
        for step in range(args.warmup + args.steps):
            start = now(device)
            optimizer.zero_grad(set_to_none=True)
            _, loss = model(inputs, targets)
            loss.backward()  # Native DDP's reducer synchronizes bucketed grads here.
            optimizer.step()
            elapsed = now(device) - start
            if step >= args.warmup:
                timings.append(elapsed)
        checksum = torch.stack([p.detach().float().sum() for p in model.module.parameters()]).sum()
        low, high = checksum.clone(), checksum.clone()
        dist.all_reduce(low, op=dist.ReduceOp.MIN)
        dist.all_reduce(high, op=dist.ReduceOp.MAX)
        if not torch.allclose(low, high, rtol=1e-5, atol=1e-5):
            raise RuntimeError("replica checksum mismatch")
        if rank == 0:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            new_file = not args.output.exists()
            fields = ["model", "implementation", "world_size", "batch_per_rank", "sequence_length", "steps", "bucket_cap_mb", "static_graph", "gradient_as_bucket_view", "mean_step_ms", "min_step_ms", "final_loss"]
            with args.output.open("a", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                if new_file:
                    writer.writeheader()
                writer.writerow({"model": "tLM-GPT", "implementation": "native-ddp", "world_size": world_size, "batch_per_rank": args.batch_size, "sequence_length": args.sequence_length, "steps": args.steps, "bucket_cap_mb": args.bucket_cap_mb, "static_graph": args.static_graph, "gradient_as_bucket_view": args.gradient_as_bucket_view, "mean_step_ms": round(1000 * sum(timings) / len(timings), 3), "min_step_ms": round(1000 * min(timings), 3), "final_loss": round(loss.item(), 6)})
            print(f"native-ddp, world_size={world_size}, mean_step_ms={1000 * sum(timings) / len(timings):.3f}")
    finally:
        finish()


if __name__ == "__main__":
    main()
