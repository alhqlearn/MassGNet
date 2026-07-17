"""Checkpoint loading helpers shared across inference and evaluation.

The project writes two flavours of checkpoint:

* **Raw state dicts** — the simulated-only path saves ``model.to`` as a bare
  ``state_dict``.
* **Full checkpoints** — the combined trainer saves a dictionary that wraps the
  weights under ``"model_state_dict"`` alongside optimizer/scheduler state.

The helpers here accept either form and also strip the ``module.`` prefix left
behind by :class:`torch.nn.DataParallel`, so a model trained on multiple GPUs
can be restored on a single device.
"""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import TYPE_CHECKING, Union

if TYPE_CHECKING:  # Avoid importing torch at module load time.
    import torch

    from ..config import ParameterDict


def load_checkpoint_into_model(
    model: "torch.nn.Module",
    model_path: Union[str, Path],
    device: "torch.device",
) -> None:
    """Load weights from ``model_path`` into ``model`` in place.

    Handles both raw ``state_dict`` files and full checkpoint dictionaries, and
    strips any ``module.`` prefix from parameter names.

    Args:
        model: The model instance to populate.
        model_path: Path to the checkpoint on disk.
        device: Device the tensors should be mapped to while loading.
    """
    import torch

    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        checkpoint = checkpoint["model_state_dict"]

    clean: "OrderedDict[str, torch.Tensor]" = OrderedDict()
    for key, value in checkpoint.items():
        clean[key[7:] if key.startswith("module.") else key] = value
    model.load_state_dict(clean)


def build_model_from_checkpoint(
    parameter_dict: "ParameterDict",
    model_path: Union[str, Path],
    device: "torch.device",
) -> "torch.nn.Module":
    """Construct an :class:`ImprovedTransformer` and restore its weights.

    Args:
        parameter_dict: Model/hyper-parameter configuration.
        model_path: Path to the checkpoint on disk.
        device: Device to place the model on.

    Returns:
        The model in ``eval`` mode with weights loaded.
    """
    from ..models.transformer import ImprovedTransformer

    model = ImprovedTransformer(parameter_dict).to(device)
    load_checkpoint_into_model(model, model_path, device)
    model.eval()
    return model


def resolve_checkpoint_path(
    parameter_dict: "ParameterDict",
    explicit_path: Union[str, Path, None] = None,
) -> Path:
    """Pick a checkpoint file, preferring an explicit path then best/last.

    Args:
        parameter_dict: Configuration containing ``model_name``.
        explicit_path: A user-supplied path that, if given, wins outright.

    Returns:
        The resolved checkpoint path.

    Raises:
        FileNotFoundError: If no usable checkpoint can be found.
    """
    if explicit_path is not None:
        return Path(explicit_path)

    model_dir = Path.cwd() / "model" / parameter_dict["model_name"]
    best = model_dir / "best_model.to"
    final = model_dir / "model.to"
    if best.exists():
        return best
    if final.exists():
        return final
    raise FileNotFoundError(
        f"No checkpoint found in {model_dir}. Pass an explicit path instead."
    )
