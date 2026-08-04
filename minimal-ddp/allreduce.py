"""Educational all-reduce implementations. All functions SUM in place."""

from __future__ import annotations

import torch
import torch.distributed as dist


def builtin(tensor: torch.Tensor, *, async_op: bool = False):
    """PyTorch's backend-selected all_reduce (NCCL ring/tree on most GPUs)."""
    return dist.all_reduce(tensor, op=dist.ReduceOp.SUM, async_op=async_op)


def reduce_broadcast(tensor: torch.Tensor, *, async_op: bool = False):
    """Reduce every rank into rank 0, then broadcast the resulting sum."""
    if async_op:
        raise ValueError("reduce_broadcast is deliberately synchronous")
    dist.reduce(tensor, dst=0, op=dist.ReduceOp.SUM)
    dist.broadcast(tensor, src=0)
    return None


def point_to_point(tensor: torch.Tensor, *, async_op: bool = False):
    """A transparent but root-bottlenecked reduce + broadcast using send/recv."""
    if async_op:
        raise ValueError("point_to_point is deliberately synchronous")
    rank, size = dist.get_rank(), dist.get_world_size()
    result = tensor.clone()
    if rank == 0:
        for source in range(1, size):
            received = torch.empty_like(tensor)
            dist.recv(received, src=source)
            result.add_(received)
        for destination in range(1, size):
            dist.send(result, dst=destination)
    else:
        dist.send(tensor, dst=0)
        dist.recv(result, src=0)
    tensor.copy_(result)
    return None


def reduce_scatter_all_gather(tensor: torch.Tensor, *, async_op: bool = False):
    """Compose an all-reduce from reduce_scatter_tensor and all_gather_into_tensor."""
    if async_op:
        raise ValueError("reduce_scatter_all_gather is deliberately synchronous")
    size = dist.get_world_size()
    original_shape, n = tensor.shape, tensor.numel()
    padded_n = ((n + size - 1) // size) * size
    flat = torch.nn.functional.pad(tensor.reshape(-1), (0, padded_n - n))
    reduced_shard = torch.empty(padded_n // size, device=tensor.device, dtype=tensor.dtype)
    dist.reduce_scatter_tensor(reduced_shard, flat, op=dist.ReduceOp.SUM)
    gathered = torch.empty_like(flat)
    dist.all_gather_into_tensor(gathered, reduced_shard)
    tensor.copy_(gathered[:n].reshape(original_shape))
    return None


def ring(tensor: torch.Tensor, *, async_op: bool = False):
    """Hand-written ring all-reduce: reduce-scatter followed by all-gather."""
    if async_op:
        raise ValueError("ring is deliberately synchronous")
    rank, size = dist.get_rank(), dist.get_world_size()
    if size == 1:
        return None
    original_shape, n = tensor.shape, tensor.numel()
    padded_n = ((n + size - 1) // size) * size
    flat = torch.nn.functional.pad(tensor.reshape(-1), (0, padded_n - n))
    chunks = list(flat.chunk(size))
    left, right = (rank - 1) % size, (rank + 1) % size
    for step in range(size - 1):
        send_index, recv_index = (rank - step) % size, (rank - step - 1) % size
        received = torch.empty_like(chunks[recv_index])
        requests = dist.batch_isend_irecv([
            dist.P2POp(dist.isend, chunks[send_index].contiguous(), right),
            dist.P2POp(dist.irecv, received, left),
        ])
        for request in requests:
            request.wait()
        chunks[recv_index].add_(received)
    for step in range(size - 1):
        send_index, recv_index = (rank - step + 1) % size, (rank - step) % size
        received = torch.empty_like(chunks[recv_index])
        requests = dist.batch_isend_irecv([
            dist.P2POp(dist.isend, chunks[send_index].contiguous(), right),
            dist.P2POp(dist.irecv, received, left),
        ])
        for request in requests:
            request.wait()
        chunks[recv_index] = received
    tensor.copy_(torch.cat(chunks)[:n].reshape(original_shape))
    return None


ALGORITHMS = {
    "builtin": builtin,
    "reduce_broadcast": reduce_broadcast,
    "point_to_point": point_to_point,
    "reduce_scatter_all_gather": reduce_scatter_all_gather,
    "ring": ring,
}


def all_reduce_mean(tensor: torch.Tensor, algorithm: str, *, async_op: bool = False):
    """SUM with the selected implementation, then convert it to a mean."""
    work = ALGORITHMS[algorithm](tensor, async_op=async_op)
    if work is None:
        tensor.div_(dist.get_world_size())
    return work
