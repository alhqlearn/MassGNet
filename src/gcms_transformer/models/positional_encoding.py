"""Sinusoidal positional encoding with dropout."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    """Add fixed sinusoidal positional information to token embeddings.

    Uses the classic Vaswani et al. formulation and applies dropout to the sum,
    which acts as a light regulariser on the positional signal.

    Args:
        d_model: Embedding dimensionality.
        max_len: Maximum sequence length to precompute encodings for.
        dropout: Dropout probability applied after adding the encoding.
    """

    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1) -> None:
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add positional encoding to ``x``.

        Args:
            x: Tensor of shape ``(seq_len, batch_size, d_model)``.

        Returns:
            The encoded tensor with dropout applied, same shape as ``x``.
        """
        x = x + self.pe[: x.size(0)]
        return self.dropout(x)
