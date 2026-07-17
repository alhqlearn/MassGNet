"""GPU performance configuration and Automatic Mixed Precision (AMP) helpers.

These functions centralise every performance-related global switch so that the
rest of the code base stays clean:

* :func:`configure_for_speed` -- one-time global PyTorch tuning (TF32, cuDNN
  autotuner) that is free on Ampere+ hardware.
* :func:`get_amp_dtype` -- picks the mixed-precision dtype for a device.
* :func:`amp_context` -- returns an ``autocast`` context (or a no-op for FP32).
"""

from __future__ import annotations

import os
from contextlib import nullcontext
from typing import ContextManager, Optional

import torch
from torch.amp import autocast


def configure_for_speed() -> None:
    """Apply global PyTorch performance settings. Call once at program start.

    On Ampere and newer GPUs (A40, A100, H100, RTX 30xx) this enables:

    * **TF32** matmuls -- roughly 3x faster matrix multiplies with no
      meaningful accuracy loss.
    * the **cuDNN autotuner** -- benchmarks and caches the fastest convolution
      / attention kernels for the (fixed) input shapes used during training.

    The call is a no-op on CPU-only machines.
    """
    if torch.cuda.is_available():
        # TF32 on Ampere+ -- free ~3x on matmuls, no meaningful accuracy loss.
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        # cuDNN autotuner -- finds the fastest algorithm for fixed shapes.
        torch.backends.cudnn.benchmark = True
        # Keep CUDA launches asynchronous to reduce CPU-side overhead.
        os.environ.setdefault("CUDA_LAUNCH_BLOCKING", "0")
    print("[Perf] TF32, cuDNN benchmark, non-blocking transfers enabled")


def get_amp_dtype(device: torch.device, precision: str = "auto") -> Optional[torch.dtype]:
    """Select the mixed-precision dtype for a device.

    Args:
        device: The torch device the model runs on.
        precision: One of ``"fp32"``, ``"fp16"``, ``"bf16"`` or ``"auto"``.

            * ``"fp32"`` -- disable mixed precision (baseline, slowest).
            * ``"fp16"`` -- half precision; requires a ``GradScaler``.
            * ``"bf16"`` -- bfloat16; no scaler needed (Ampere+ only).
            * ``"auto"`` -- bfloat16 on Ampere+, otherwise fp16.

    Returns:
        The chosen ``torch.dtype``, or ``None`` to signal "no autocast" (FP32).
    """
    if precision == "fp32":
        return None  # Signal: no autocast at all.
    if precision == "fp16":
        return torch.float16
    if precision == "bf16":
        return torch.bfloat16

    # precision == "auto"
    if device.type == "cpu":
        return torch.bfloat16
    capability = torch.cuda.get_device_capability(device)
    # BF16 on Ampere+ (sm_80+), FP16 on older GPUs.
    if capability[0] >= 8:
        return torch.bfloat16
    return torch.float16


def amp_context(device: torch.device, amp_dtype: Optional[torch.dtype]) -> ContextManager:
    """Return an ``autocast`` context, or a no-op context for FP32.

    Args:
        device: The device whose ``type`` drives ``autocast``.
        amp_dtype: The dtype from :func:`get_amp_dtype`. ``None`` means FP32,
            in which case a :class:`contextlib.nullcontext` is returned.

    Returns:
        A context manager suitable for use in a ``with`` statement.
    """
    if amp_dtype is None:
        return nullcontext()
    return autocast(device_type=device.type, dtype=amp_dtype)
