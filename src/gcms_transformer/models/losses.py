"""Label-smoothed cross-entropy loss.

Label smoothing distributes a small amount of probability mass off the target
token, which discourages the decoder from becoming over-confident and tends to
improve generalisation on sequence tasks like SMILES generation.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class LabelSmoothingCrossEntropy(nn.Module):
    """Cross-entropy loss with label smoothing and padding-index masking.

    Args:
        ignore_index: Target index to ignore (the padding token).
        epsilon: Smoothing strength in ``[0, 1)``; ``0`` reduces to plain
            negative log-likelihood.
        reduction: ``"mean"``, ``"sum"`` or ``"none"``.
    """

    def __init__(self, ignore_index: int, epsilon: float = 0.1, reduction: str = "mean") -> None:
        super().__init__()
        self.ignore_index = ignore_index
        self.epsilon = epsilon
        self.reduction = reduction

    @staticmethod
    def linear_combination(x: torch.Tensor, y: torch.Tensor, epsilon: float) -> torch.Tensor:
        """Return ``epsilon * x + (1 - epsilon) * y``."""
        return epsilon * x + (1 - epsilon) * y

    @staticmethod
    def reduce_loss(loss: torch.Tensor, reduction: str = "mean") -> torch.Tensor:
        """Apply the configured reduction to a per-element loss tensor."""
        if reduction == "mean":
            return loss.mean()
        if reduction == "sum":
            return loss.sum()
        return loss

    def forward(self, preds: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute the label-smoothed loss.

        Args:
            preds: Logits of shape ``(N, vocab_size)``.
            target: Target indices of shape ``(N,)``.

        Returns:
            The (reduced) scalar loss.
        """
        n = preds.size()[-1]
        log_preds = F.log_softmax(preds, dim=-1)
        loss = self.reduce_loss(-log_preds.sum(dim=-1), self.reduction)
        nll = F.nll_loss(
            log_preds, target, ignore_index=self.ignore_index, reduction=self.reduction
        )
        return self.linear_combination(loss / n, nll, self.epsilon)
