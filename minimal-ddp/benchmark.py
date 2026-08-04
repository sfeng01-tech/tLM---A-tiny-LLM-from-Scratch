"""Run a reproducible hook/no-hook DDP communication benchmark."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import torch
import torch.distributed as dist

# torchrun executes this file with minimal-ddp/ first on sys.path; add the repo.
REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

try:  # `torchrun minimal-ddp/benchmark.py` executes this as a script.
    from .allreduce import ALGORITHMS
    from .comms import finish, now, setup
    from .hooks import GradientSynchronizer
except ImportError:
    from allreduce import ALGORITHMS
    from comms import finish, now, setup
    from hooks import GradientSynchronizer
from model.gpt import GPT
from utilities.config import context, vocab_size


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm", choices=ALGORITHMS, default="builtin")
    parser.add_argument("--hooks", action="store_true", help="Launch collectives as gradients become ready.")
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8, help="Per-rank batch size.")
    parser.add_argument("--sequence-length", type=int, default=context, help="Tokens per example (at most tLM's context window).")
    parser.add_argument("--output", type=Path, default=Path("minimal-ddp/results.csv"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 1 <= args.sequence_length <= context:
        raise ValueError(f"--sequence-length must be in [1, {context}]")
    rank, world_size, device = setup()
    try:
        torch.manual_seed(1234)  # Identical replicas are required for data parallelism.
        if device.type == "cuda":
            torch.cuda.manual_seed_all(1234)
        # This is the repository's GPT/tLM, not the earlier synthetic MLP.
        model = GPT().to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        synchronizer = GradientSynchronizer(model, args.algorithm, args.hooks)
        generator = torch.Generator(device=device).manual_seed(10_000 + rank)
        inputs = torch.randint(vocab_size, (args.batch_size, args.sequence_length), generator=generator, device=device)
        targets = torch.randint(vocab_size, (args.batch_size, args.sequence_length), generator=generator, device=device)
        timings: list[float] = []
        for step in range(args.warmup + args.steps):
            start = now(device)
            optimizer.zero_grad(set_to_none=True)
            _, loss = model(inputs, targets)
            loss.backward()
            synchronizer.synchronize()
            optimizer.step()
            elapsed = now(device) - start
            if step >= args.warmup:
                timings.append(elapsed)
        # Every replica must agree after the final optimizer step.
        checksum = torch.stack([p.detach().float().sum() for p in model.parameters()]).sum()
        low, high = checksum.clone(), checksum.clone()
        dist.all_reduce(low, op=dist.ReduceOp.MIN)
        dist.all_reduce(high, op=dist.ReduceOp.MAX)
        if not torch.allclose(low, high, rtol=1e-5, atol=1e-5):
            raise RuntimeError("replica checksum mismatch: gradients were not synchronized")
        if rank == 0:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            new_file = not args.output.exists()
            with args.output.open("a", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=["model", "world_size", "algorithm", "hooks", "batch_per_rank", "sequence_length", "steps", "mean_step_ms", "min_step_ms", "final_loss"])
                if new_file:
                    writer.writeheader()
                writer.writerow({"model": "tLM-GPT", "world_size": world_size, "algorithm": args.algorithm, "hooks": args.hooks, "batch_per_rank": args.batch_size, "sequence_length": args.sequence_length, "steps": args.steps, "mean_step_ms": round(1000 * sum(timings) / len(timings), 3), "min_step_ms": round(1000 * min(timings), 3), "final_loss": round(loss.item(), 6)})
            print(f"{args.algorithm=}, hooks={args.hooks}, world_size={world_size}, mean_step_ms={1000 * sum(timings) / len(timings):.3f}")
        synchronizer.close()
    finally:
        finish()


if __name__ == "__main__":
    main()
