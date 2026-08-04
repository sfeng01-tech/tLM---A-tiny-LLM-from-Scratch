#!/usr/bin/env bash
# Native DDP baseline. Override NPROC, STEPS, BATCH_SIZE, or SEQ_LEN as needed.
set -euo pipefail

torchrun --nnodes=1 --nproc_per_node="${NPROC:-2}" --master_addr=127.0.0.1 --master_port="${MASTER_PORT:-29501}" \
  minimal-ddp/native_ddp.py --steps "${STEPS:-30}" --batch-size "${BATCH_SIZE:-8}" \
  --sequence-length "${SEQ_LEN:-512}" --bucket-cap-mb "${BUCKET_CAP_MB:-25}" \
  --output "${OUTPUT:-minimal-ddp/native_results.csv}"
