#!/usr/bin/env bash
# Run from the repository root. Override NPROC, STEPS, BATCH_SIZE, or SEQ_LEN as needed.
set -euo pipefail

nproc="${NPROC:-2}"
steps="${STEPS:-30}"
batch_size="${BATCH_SIZE:-8}"
sequence_length="${SEQ_LEN:-512}"
output="${OUTPUT:-minimal-ddp/results.csv}"

for algorithm in builtin reduce_broadcast point_to_point reduce_scatter_all_gather ring; do
  for hook_flag in "" "--hooks"; do
    torchrun --nnodes=1 --nproc_per_node="$nproc" --master_addr=127.0.0.1 --master_port=29500 minimal-ddp/benchmark.py \
      --algorithm "$algorithm" $hook_flag --steps "$steps" --batch-size "$batch_size" \
      --sequence-length "$sequence_length" --output "$output"
  done
done
