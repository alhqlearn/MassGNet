"""Cross-cutting utilities: GPU/performance tuning and memory housekeeping."""

from __future__ import annotations

from .performance import amp_context, configure_for_speed, get_amp_dtype
from .memory import prune_old_checkpoints, release_memory_to_os

__all__ = [
    "amp_context",
    "configure_for_speed",
    "get_amp_dtype",
    "prune_old_checkpoints",
    "release_memory_to_os",
]
