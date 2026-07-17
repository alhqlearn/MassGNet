"""Neural network components: embeddings, encoders, the transformer and losses."""

from __future__ import annotations

from .losses import LabelSmoothingCrossEntropy
from .positional_encoding import PositionalEncoding
from .embeddings import IntensityGatedEmbedding, SpectralFeatureExtractor
from .peak_encoder import PeakRelationshipEncoder
from .transformer import ImprovedTransformer

__all__ = [
    "LabelSmoothingCrossEntropy",
    "PositionalEncoding",
    "IntensityGatedEmbedding",
    "SpectralFeatureExtractor",
    "PeakRelationshipEncoder",
    "ImprovedTransformer",
]
