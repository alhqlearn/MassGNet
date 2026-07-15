"""Optional self-attention encoder over peaks.

Mass-spectral peaks are not independent: fragment ions relate to one another,
isotopes form clusters, and neutral losses create characteristic mass
differences. This pre-encoder lets peaks attend to each other before the main
transformer encoder, so those relationships can be modelled explicitly. It is
toggled by the ``use_peak_relationship_encoder`` config flag.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


class PeakRelationshipEncoder(nn.Module):
    """A pre-norm transformer encoder that models inter-peak relationships.

    Args:
        d_model: Embedding dimensionality.
        nhead: Number of attention heads.
        num_layers: Number of stacked encoder layers.
        dim_feedforward: Hidden size of the feed-forward sub-layers.
        dropout: Dropout probability.
    """

    def __init__(
        self,
        d_model: int,
        nhead: int = 8,
        num_layers: int = 8,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=False,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(d_model),
        )

    def forward(
        self, x: torch.Tensor, src_key_padding_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Run self-attention over the peak sequence.

        Args:
            x: Tensor of shape ``(seq_len, batch, d_model)``.
            src_key_padding_mask: Boolean padding mask of shape ``(batch, seq_len)``.

        Returns:
            The contextualised peak representation, same shape as ``x``.
        """
        return self.transformer(x, src_key_padding_mask=src_key_padding_mask)
