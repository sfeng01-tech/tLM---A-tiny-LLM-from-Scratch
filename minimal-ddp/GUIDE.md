# Learning guide: read the implementation line by line

Read the files in this order: `comms.py`, `../model/gpt.py`, `allreduce.py`,
`hooks.py`, then `benchmark.py`. The numbered notes correspond to the logical
lines and blocks in the source, so keep the file open beside this guide.

## `comms.py`

1. The imports provide environment access, a monotonic timer, PyTorch, and
   `torch.distributed` (aliased as `dist`).
2. `setup()` reads `RANK` and `WORLD_SIZE`. `torchrun` creates one process per
   rank; rank is a process identity and world size is the number of replicas.
3. `LOCAL_RANK` identifies the local GPU. CUDA selects `nccl`; CPU selects
   `gloo`, making the experiment portable.
4. `init_process_group` connects the ranks. No collective is valid before it.
5. CUDA launches work asynchronously. `sync()` waits for the CUDA stream, and
   `now()` calls it before `perf_counter` so timings include queued work.

## `model/gpt.py` (the real tLM workload)

1. `GPT` is the repository's real model: token and position embeddings, seven
   transformer blocks, layer normalization, and a vocabulary projection.
2. `forward` adds learned positions to token embeddings, runs the transformer
   stack, and calculates next-token cross-entropy when targets are supplied.
3. In DDP every rank owns this full model. Its local token batch yields local
   gradients; averaging those gradients gives the same update on each replica.

## `allreduce.py`

1. Every algorithm mutates its input to the global **sum**. The
   `all_reduce_mean` wrapper divides by world size so gradient scale matches a
   global-batch mean.
2. `builtin` delegates to `dist.all_reduce`; NCCL/Gloo chooses its optimized
   implementation. It is the meaningful performance reference.
3. `reduce_broadcast` sums everything at rank 0, then copies it back. It is
   easy to understand but makes rank 0 a bottleneck.
4. `point_to_point` spells that out: nonzero ranks `send`, rank 0 accumulates
   in `result`, then rank 0 sends the result back. `empty_like` makes a correct
   receive buffer.
5. `reduce_scatter_all_gather` pads a flattened gradient to equal shards.
   `reduce_scatter_tensor` produces one summed shard per rank;
   `all_gather_into_tensor` rebuilds the whole result; slice and reshape remove
   padding and restore its shape.
6. `ring` explicitly implements reduce-scatter then all-gather. Each loop sends
   right and receives left. `batch_isend_irecv` posts both operations before
   waiting, avoiding a simple send-then-receive deadlock.
7. `ALGORITHMS` is the CLI lookup table. Add a function with the same signature
   and one dictionary entry to try a new method.
8. Async work is deliberately supported only by `builtin`. Division happens
   later, after `work.wait()`, because dividing an unfinished SUM would race.

## `hooks.py`

1. `GradientSynchronizer` owns the policy, hook handles, and in-flight work.
2. Without hooks, `synchronize()` loops through completed `.grad` tensors only
   after `backward()`—the baseline that cannot overlap compute and communication.
3. With hooks, `parameter.register_hook(hook)` invokes `hook(grad)` when
   autograd produces each gradient. Backward generally reaches later layers
   first.
4. For the builtin algorithm, the hook starts async all-reduce and saves
   `(grad, work)` rather than waiting. Autograd can compute later gradients as
   the backend progresses communication.
5. Before `optimizer.step()`, `synchronize()` waits, divides each SUM by world
   size, and clears the list. An optimizer must never see an incomplete grad.
6. Custom algorithms run synchronously in hooks: useful placement baselines,
   but not overlap claims. `close()` removes hooks if this object is reused.

## `benchmark.py`

1. `parse_args()` makes every result reproducible. Batch size is *per rank*, so
   global batch is `batch_size * world_size`; sequence length is bounded by the
   tLM context window.
2. `main()` sets up ranks, seeds before model construction, and creates an
   optimizer. Equal initialization is a data-parallel invariant.
3. Input seeds include rank, so replicas process different synthetic token and
   target batches. Replace this only with a rank-sharded real token dataset when
   measuring end-to-end training.
4. The loop is the canonical order: clear gradients, forward, backward,
   synchronize, then update. Warm-up rows are discarded.
5. The checksum MIN/MAX reduction verifies all replicas match after the final
   update. It turns a silent synchronization error into a clear failure.
6. Only rank 0 appends the CSV, preventing concurrent writes. `finally` always
   destroys the process group.

## `run_matrix.sh`

1. `set -euo pipefail` stops on failures and undefined variables.
2. `${NAME:-default}` lets you override settings without editing the script.
3. The nested loops produce five algorithms times hook/no-hook, appending one
   CSV row per configuration.

## Native DDP guide

1. `native_ddp.py` constructs `GPT` exactly like `benchmark.py`, then wraps it
   in `DistributedDataParallel`. Every rank retains a full tLM replica.
2. The ordinary `loss.backward()` is the important difference: native DDP's
   reducer has already registered hooks, groups gradients into buckets, starts
   backend all-reduces as buckets become ready, and waits before the optimizer
   can use a bucket.
3. `bucket_cap_mb` controls the latency/overlap trade-off. Unlike the manual
   hook experiment, the native implementation combines many small parameters
   before communicating.
4. `static_graph=True` is appropriate only when the same parameters participate
   in every iteration; tLM has a static graph, so it is a useful benchmark flag.
5. `gradient_as_bucket_view=True` lets `.grad` tensors share bucket storage,
   lowering memory use. Do not call `detach_()` on such gradients.
6. Compare the native CSV with manual results only with identical world size,
   per-rank batch, sequence length, warm-up, device, and precision.

## Strong tech-blog extensions

1. **Scaling:** plot throughput and speedup for 1, 2, 4, and 8 GPUs, once with
   per-rank batch fixed and again with global batch fixed.
2. **Crossover:** sweep sequence length and batch size to find where hook overlap
   begins to help. This creates an evidence-based compute/communication story.
3. **Buckets:** add bucketed async hooks and sweep 1–100 MB. Small buckets can
   overlap but pay latency many times; large buckets do the reverse.
4. **Topology:** repeat on PCIe versus NVLink, or one node versus networked
   nodes. Always report hardware, backend, PyTorch version, and interconnect.
5. **Communication volume:** report gradient bytes and effective bandwidth,
   paired with a profiler trace rather than step time alone.
6. **Precision/accumulation:** compare FP32, BF16, AMP, and final-microbatch
   synchronization. This shows the memory/latency/collective-count trade-off.
7. **Production DDP:** compare native `DistributedDataParallel` settings such
   as `static_graph=True`, `gradient_as_bucket_view=True`, and `bucket_cap_mb`.
   Present this implementation as an explanation of internals, not a replacement.

For every chart use repeated runs with median/p95 or error bars, fixed warm-up,
and separate data loading from compute and communication.
