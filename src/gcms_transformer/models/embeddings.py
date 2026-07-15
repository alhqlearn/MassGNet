"""Source-side embeddings that fuse ``m/z`` identity with intensity features.

A peak carries two kinds of information: *which* fragment (its ``m/z``) and *how
strong* it is (its intensity, and its rank relative to other peaks). These
modules turn both into a single embedding via an intensity-driven gate, so the
model can weight fragment identities by how informative the peak is.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class SpectralFeatureExtractor(nn.Module):
    """Derive per-peak intensity features using MS domain knowledge.

    Three features are produced per peak:

    * **absolute** intensity (already max-normalised during preprocessing),
    * **rank** -- the peak's normalised position when peaks are sorted by
      intensity (captures relative importance independent of magnitude),
    * **log** intensity -- ``log1p(100 * intensity) / 5`` to compress dynamic
      range and expose weak-but-diagnostic peaks.

    A previously-used "relative intensity" channel was removed: because spectra
    are max-normalised upstream, it was numerically identical to the absolute
    channel and therefore redundant.
    """

    #: Number of features emitted per peak. Downstream projections read this so
    #: the layer sizes stay in sync automatically.
    num_features: int = 3

    def forward(self, intensities: torch.Tensor) -> torch.Tensor:
        """Compute per-peak features.

        Args:
            intensities: Tensor of shape ``(batch, seq_len)``.

        Returns:
            Feature tensor of shape ``(batch, seq_len, num_features)``.
        """
        _, seq_len = intensities.shape

        abs_intensity = intensities.unsqueeze(-1)

        ranks = torch.argsort(torch.argsort(intensities, dim=1, descending=True), dim=1)
        rank_norm = (ranks.float() / seq_len).unsqueeze(-1)

        log_intensity = torch.log1p(intensities * 100).unsqueeze(-1) / 5.0

        return torch.cat([abs_intensity, rank_norm, log_intensity], dim=-1)


class IntensityGatedEmbedding(nn.Module):
    """Combine ``m/z`` embeddings with intensity features via a learned gate.

    The ``m/z`` embedding is multiplied element-wise by a sigmoid gate derived
    from the intensity features, then concatenated with a projected intensity
    representation and fused back down to ``d_model``. Intuitively, the gate lets
    strong/diagnostic peaks contribute their fragment identity more strongly.

    Args:
        vocab_size: Source (``m/z``) vocabulary size.
        d_model: Embedding dimensionality.
        dropout: Dropout used inside the projection/gate MLPs.
    """

    def __init__(self, vocab_size: int, d_model: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.d_model = d_model

        self.mz_embedding = nn.Embedding(vocab_size, d_model)
        self.feature_extractor = SpectralFeatureExtractor()
        n_feat = self.feature_extractor.num_features

        self.feature_projection = nn.Sequential(
            nn.Linear(n_feat, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, d_model),
            nn.Tanh(),
        )

        self.gate = nn.Sequential(
            nn.Linear(n_feat, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, d_model),
            nn.Sigmoid(),
        )

        self.output_projection = nn.Linear(d_model * 2, d_model)
        self.layer_norm = nn.LayerNorm(d_model)

    def forward(self, mz_tokens: torch.Tensor, intensities: torch.Tensor) -> torch.Tensor:
        """Embed a batch of peak sequences.

        Args:
            mz_tokens: ``m/z`` token indices of shape ``(batch, seq_len)``.
            intensities: Matching intensities of shape ``(batch, seq_len)``.

        Returns:
            Fused embeddings of shape ``(batch, seq_len, d_model)``.
        """
        mz_emb = self.mz_embedding(mz_tokens)
        spectral_features = self.feature_extractor(intensities)
        intensity_features = self.feature_projection(spectral_features)
        gate_values = self.gate(spectral_features)
        gated_mz = mz_emb * gate_values
        combined = torch.cat([gated_mz, intensity_features], dim=-1)
        output = self.output_projection(combined)
        return self.layer_norm(output)
