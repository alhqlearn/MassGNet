"""Memory- and disk-housekeeping helpers for long training runs.

Two failure modes bite multi-hour training jobs:

1. **Creeping RSS.** Building and discarding multi-gigabyte Python lists every
   epoch fragments the glibc heap; freed arenas are not returned to the OS, so
   resident memory climbs until the process is OOM-killed (the classic
   "crashes around epoch 20"). :func:`release_memory_to_os` hands that memory
   back explicitly.
2. **Full disk.** Writing a full model+optimizer checkpoint every epoch and
   never deleting them fills the disk mid-run. :func:`prune_old_checkpoints`
   keeps only the most recent ``keep_last_n`` per-epoch checkpoints.
"""

from __future__ import annotations

import ctypes
import ctypes.util
from pathlib import Path


def release_memory_to_os() -> None:
    """Best-effort return of freed heap memory to the OS (Linux/glibc only).

    Repeatedly allocating and freeing large per-epoch lists fragments the heap;
    glibc often keeps the freed arenas, so RSS creeps up epoch after epoch.
    ``malloc_trim(0)`` asks glibc to return that memory to the operating
    system. This is a no-op on platforms without ``malloc_trim``.
    """
    try:
        libc = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6")
        if hasattr(libc, "malloc_trim"):
            libc.malloc_trim(0)
    except Exception:
        # Non-glibc platforms (macOS, Windows) simply skip this optimisation.
        pass


def prune_old_checkpoints(epochs_path: Path, keep_last_n: int) -> None:
    """Delete all but the most recent ``keep_last_n`` per-epoch checkpoints.

    Each per-epoch checkpoint stores model **and** optimizer state (several GB
    for large models). ``best_model.to`` and ``model.to`` live under different
    names and are never touched by this function.

    Args:
        epochs_path: Directory containing ``model_epoch_<N>.to`` files.
        keep_last_n: How many recent checkpoints to keep. ``0`` (or negative)
            disables pruning entirely.
    """
    if not keep_last_n or keep_last_n <= 0:
        return
    try:
        checkpoints = sorted(
            epochs_path.glob("model_epoch_*.to"),
            key=lambda p: int(p.stem.split("_")[-1]),
        )
        for old in checkpoints[:-keep_last_n]:
            try:
                old.unlink()
            except OSError:
                pass
    except Exception:
        # Pruning is a convenience; never let it break a training run.
        pass
