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
        def hook(parameter: torch.Tensor) -> None:
            """Run after autograd has safely accumulated ``parameter.grad``."""
            grad = parameter.grad
            if grad is None:
                return
            # Only builtin supports async work; other algorithms stay correct but sync here.
            if self.algorithm == "builtin":
                work = all_reduce_mean(grad, self.algorithm, async_op=True)
                self.pending.append((grad, work))
            else:
                all_reduce_mean(grad, self.algorithm)

        for parameter in self.model.parameters():
            if parameter.requires_grad:
                # A standard tensor hook runs before `.grad` accumulation. This
                # post-accumulate hook makes the async collective operate on the
                # exact tensor the optimizer will consume after `synchronize()`.
                self.handles.append(parameter.register_post_accumulate_grad_hook(hook))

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
