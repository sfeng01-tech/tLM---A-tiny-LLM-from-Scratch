"""Synchronization policies used by the benchmark."""

from __future__ import annotations

import torch

try:  # Supports both `python file.py` and package-style imports.
    from .allreduce import all_reduce_mean
except ImportError:
    from allreduce import all_reduce_mean


class GradientSynchronizer:
    """Either synchronize after backward or launch one async collective per grad."""

    def __init__(self, model: torch.nn.Module, algorithm: str, use_hooks: bool) -> None:
        self.model = model
        self.algorithm = algorithm
        self.use_hooks = use_hooks
        self.pending: list[tuple[torch.Tensor, object]] = []
        self.handles: list[torch.utils.hooks.RemovableHandle] = []
        if use_hooks:
            self._register_hooks()

    def _register_hooks(self) -> None:
        def hook(grad: torch.Tensor) -> torch.Tensor:
            # Only builtin supports async work; other algorithms stay correct but sync here.
            if self.algorithm == "builtin":
                work = all_reduce_mean(grad, self.algorithm, async_op=True)
                self.pending.append((grad, work))
            else:
                all_reduce_mean(grad, self.algorithm)
            return grad

        for parameter in self.model.parameters():
            if parameter.requires_grad:
                self.handles.append(parameter.register_hook(hook))

    def synchronize(self) -> None:
        """Finish hook-launched work, or reduce every completed gradient now."""
        if self.use_hooks:
            for grad, work in self.pending:
                work.wait()
                grad.div_(torch.distributed.get_world_size())
            self.pending.clear()
            return
        for parameter in self.model.parameters():
            if parameter.grad is not None:
                all_reduce_mean(parameter.grad, self.algorithm)

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()
