"""Training subpackage: schedulers, early stopping and training loops.

Public API
----------
Schedulers (:mod:`gcms_transformer.training.schedulers`):
    ``LRScheduler`` (simulated workflow), ``WarmupCosineScheduler`` (combined
    workflow).

Utilities:
    ``EarlyStopping`` (:mod:`gcms_transformer.training.early_stopping`).

Training loops:
    ``train_model`` (simulated-only, :mod:`gcms_transformer.training.trainer`),
    ``train_combined`` (simulated + real, primary workflow,
    :mod:`gcms_transformer.training.combined_trainer`).
"""

from .combined_trainer import train_combined
from .early_stopping import EarlyStopping
from .schedulers import LRScheduler, WarmupCosineScheduler
from .trainer import train_model

__all__ = [
    "LRScheduler",
    "WarmupCosineScheduler",
    "EarlyStopping",
    "train_model",
    "train_combined",
]
