"""Learning-rate schedulers for the two training workflows.

:class:`LRScheduler`
    A :class:`torch.optim.lr_scheduler.LambdaLR` subclass used by the
    *simulated-only* workflow. Supports ``"warmup"`` and
    ``"warmup_and_cycle"`` schedules configured entirely through the parameter
    dictionary. It queries the training set size from a
    :class:`~gcms_transformer.data.batching.BatchGenerator` to convert
    epoch-based settings into step counts.

:class:`WarmupCosineScheduler`
    A lightweight, optimizer-agnostic scheduler used by the *combined*
    workflow. Performs linear warmup followed by cosine annealing to
    ``eta_min``. It is deliberately not a ``LambdaLR`` subclass so its internal
    step counter can be checkpointed and restored directly.
"""

from __future__ import annotations

import math
from typing import List

import torch

from ..config import ParameterDict
from ..data.batching import BatchGenerator

__all__ = ["LRScheduler", "WarmupCosineScheduler"]


class LRScheduler(torch.optim.lr_scheduler.LambdaLR):
    """Warmup (and optional cyclic decay) schedule for the simulated workflow.

    The schedule type is selected via ``parameter_dict["learning_rate_scheduler"]``:

    ``"warmup"``
        Linear warmup to the base LR over ``warmup_epochs`` then constant.
    ``"warmup_and_cycle"``
        Linear warmup followed by repeated exponential-decay cycles of length
        ``cycle_period_epochs`` down to ``decay_to`` of the base LR.

    Any other value yields a constant multiplier of ``1``.
    """

    def __init__(self, optim: torch.optim.Optimizer, parameter_dict: ParameterDict) -> None:
        self.parameter_dict = parameter_dict
        self.scheduler_type = parameter_dict["learning_rate_scheduler"]
        self.train_datapoints = BatchGenerator(
            parameter_dict,
            dataset=parameter_dict["train_dataset"],
            subset="train",
        ).get_set_size()
        self.batch_size = parameter_dict["batch_size"]
        self.total_epochs = parameter_dict["epochs"]
        self.total_steps = self.total_epochs * (self.train_datapoints / self.batch_size)
        self.warmup_epochs = parameter_dict["warmup_epochs"]
        self.warmup_steps = self.warmup_epochs * (self.train_datapoints / self.batch_size)
        self.cycle_period_epochs = parameter_dict.get("cycle_period_epochs", 10)
        self.cycle_period_steps = self.cycle_period_epochs * (
            self.train_datapoints / self.batch_size
        )

        scheduler_lambda = lambda steps: 1  # noqa: E731 - matches original

        if self.scheduler_type == "warmup":
            scheduler_lambda = lambda step: self.warmup(step)  # noqa: E731
        if self.scheduler_type == "warmup_and_cycle":
            scheduler_lambda = lambda step: self.warmup_and_cycle(step)  # noqa: E731

        super().__init__(optim, scheduler_lambda)

    def warmup_and_cycle(self, step: float) -> float:
        """Return the LR multiplier for warmup-then-cyclic-decay at ``step``."""
        decay = self.parameter_dict.get("decay_to", 0.1) ** (1 / self.cycle_period_steps)
        residue_steps = (self.total_steps - self.warmup_steps) % self.cycle_period_steps

        if step < self.warmup_steps:
            return (1 / self.warmup_steps) * step
        elif step < (self.warmup_steps + self.cycle_period_steps):
            return math.pow(decay, step - self.warmup_steps)
        elif step > (self.total_steps - residue_steps - self.cycle_period_steps):
            return math.pow(
                decay, step - (self.total_steps - residue_steps - self.cycle_period_steps)
            )
        else:
            return math.pow(decay, (step - self.warmup_steps) % self.cycle_period_steps)

    def warmup(self, step: float) -> float:
        """Return the LR multiplier for the plain linear-warmup schedule."""
        if step < self.warmup_steps:
            return max(1e-6, (1 / max(1, self.warmup_steps)) * step)
        return 1.0


class WarmupCosineScheduler:
    """Linear warmup followed by cosine annealing to ``eta_min``.

    Unlike PyTorch's built-in schedulers this class stores an explicit
    ``current_step`` counter and derives the LR from the optimizer's original
    base LRs, which makes exact checkpoint restore trivial (simply assign the
    saved ``current_step``).

    Parameters
    ----------
    optimizer:
        The optimizer whose param-group learning rates will be updated.
    warmup_steps:
        Number of optimizer steps spent linearly ramping up to the base LR.
    total_steps:
        Total number of optimizer steps in the run.
    eta_min:
        Final (minimum) learning rate at the end of the cosine schedule.
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_steps: int,
        total_steps: int,
        eta_min: float = 1e-7,
    ) -> None:
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.eta_min = eta_min
        self.base_lrs: List[float] = [pg["lr"] for pg in optimizer.param_groups]
        self.current_step = 0

    def step(self) -> None:
        """Advance one step and update every param-group's learning rate."""
        self.current_step += 1
        for pg, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            pg["lr"] = self._get_lr(base_lr)

    def _get_lr(self, base_lr: float) -> float:
        """Compute the LR for a given base LR at the current step."""
        if self.current_step <= self.warmup_steps:
            return base_lr * (self.current_step / max(1, self.warmup_steps))
        progress = (self.current_step - self.warmup_steps) / max(
            1, self.total_steps - self.warmup_steps
        )
        return self.eta_min + 0.5 * (base_lr - self.eta_min) * (
            1 + math.cos(math.pi * progress)
        )

    def get_last_lr(self) -> List[float]:
        """Return the current learning rate for each param group."""
        return [self._get_lr(blr) for blr in self.base_lrs]
