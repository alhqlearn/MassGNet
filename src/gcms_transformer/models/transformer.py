"""The spectrum-to-SMILES sequence-to-sequence transformer.

The encoder consumes a sequence of peaks (``m/z`` tokens + intensities) via the
intensity-gated embedding and an optional peak-relationship pre-encoder; the
decoder autoregressively generates the SMILES token sequence. The class also
exposes separate :meth:`encode`/:meth:`decode` methods so that greedy and beam
decoders can encode the source **once** and reuse it across generation steps.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Tuple, Union

import torch
import torch.nn as nn

from .embeddings import IntensityGatedEmbedding
from .peak_encoder import PeakRelationshipEncoder
from .positional_encoding import PositionalEncoding

ParameterDict = Dict[str, Any]

#: The main encoder/decoder stacks and the peak encoder use a fixed depth of 8
#: layers. This is intentional and matches the released checkpoints; the
#: ``n_encoder_layer`` / ``n_decoder_layer`` config keys are recorded for
#: bookkeeping but do not change these stacks (see README "Architecture notes").
_FIXED_STACK_DEPTH: int = 8


class ImprovedTransformer(nn.Module):
    """Encoder-decoder transformer mapping EI mass spectra to SMILES.

    Args:
        parameter_dict: Config providing ``d_model``, ``n_heads``, ``dim_ff``,
            ``dropout``, ``src_vocab_size``, ``src_max_length``,
            ``tgt_max_length``, ``gpu`` and the optional
            ``use_peak_relationship_encoder`` flag. The target vocabulary size
            is read from the tokenizer vocab file.
    """

    def __init__(self, parameter_dict: ParameterDict) -> None:
        super().__init__()
        self.parameter_dict = parameter_dict

        if torch.cuda.is_available():
            self.device = torch.device(parameter_dict["gpu"])
        else:
            self.device = torch.device("cpu")

        self.d_model: int = parameter_dict["d_model"]
        self.nhead: int = parameter_dict["n_heads"]
        self.num_encoder_layers: int = parameter_dict["n_encoder_layer"]
        self.num_decoder_layers: int = parameter_dict["n_decoder_layer"]
        self.dim_feedforward: int = parameter_dict["dim_ff"]
        self.dropout: float = parameter_dict["dropout"]
        self.src_vocab_size: int = parameter_dict["src_vocab_size"]
        self.src_max_length: int = parameter_dict["src_max_length"]
        self.tgt_max_length: int = parameter_dict["tgt_max_length"]

        vocab_path = parameter_dict.get(
            "vocab_path", Path.cwd().joinpath("dataset", "vocab.txt")
        )
        with open(vocab_path, "r", encoding="utf-8") as handle:
            vocab = handle.readlines()
        self.tgt_vocab_size: int = len(vocab)

        # --- Source (spectrum) embedding pipeline ---
        self.src_embedding = IntensityGatedEmbedding(
            vocab_size=self.src_vocab_size,
            d_model=self.d_model,
            dropout=self.dropout,
        )
        self.src_pos_encoder = PositionalEncoding(
            self.d_model, self.src_max_length, self.dropout
        )

        # Optional peak-relationship pre-encoder (config-toggled).
        self.use_peak_relationship_encoder: bool = parameter_dict.get(
            "use_peak_relationship_encoder", True
        )
        if self.use_peak_relationship_encoder:
            self.peak_relationship_encoder = PeakRelationshipEncoder(
                d_model=self.d_model,
                nhead=self.nhead,
                num_layers=_FIXED_STACK_DEPTH,
                dim_feedforward=self.dim_feedforward,
                dropout=self.dropout,
            )
        else:
            self.peak_relationship_encoder = None
            print("[Model] Peak relationship encoder: DISABLED")

        # --- Target (SMILES) embedding pipeline ---
        self.tgt_embedding = nn.Embedding(self.tgt_vocab_size, self.d_model)
        self.tgt_pos_encoder = PositionalEncoding(
            self.d_model, self.tgt_max_length, self.dropout
        )

        # --- Encoder / decoder stacks (fixed depth; see module note) ---
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=self.nhead,
            dim_feedforward=self.dim_feedforward,
            dropout=self.dropout,
            activation="gelu",
            batch_first=False,
            norm_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=_FIXED_STACK_DEPTH, norm=nn.LayerNorm(self.d_model)
        )

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=self.d_model,
            nhead=self.nhead,
            dim_feedforward=self.dim_feedforward,
            dropout=self.dropout,
            activation="gelu",
            batch_first=False,
            norm_first=True,
        )
        self.transformer_decoder = nn.TransformerDecoder(
            decoder_layer, num_layers=_FIXED_STACK_DEPTH, norm=nn.LayerNorm(self.d_model)
        )

        self.output_projection = nn.Linear(self.d_model, self.tgt_vocab_size)

        # Cache causal masks so they are not re-allocated every forward pass.
        self._causal_mask_cache: Dict[Tuple[int, torch.device], torch.Tensor] = {}

        self._init_weights()

    def _init_weights(self) -> None:
        """Xavier-initialise matrices and normal-initialise the embeddings."""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        nn.init.normal_(
            self.src_embedding.mz_embedding.weight, mean=0, std=self.d_model ** -0.5
        )
        nn.init.normal_(self.tgt_embedding.weight, mean=0, std=self.d_model ** -0.5)

    def generate_square_subsequent_mask(self, sz: int, device: torch.device) -> torch.Tensor:
        """Return (and cache) a causal mask of shape ``(sz, sz)``."""
        key = (sz, device)
        if key not in self._causal_mask_cache:
            mask = torch.triu(torch.ones(sz, sz, device=device), diagonal=1).bool()
            self._causal_mask_cache[key] = mask
        return self._causal_mask_cache[key]

    def create_masks(
        self, src: torch.Tensor, tgt: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build source/target padding masks and the target causal mask."""
        device = src.device
        src_key_padding_mask = src == 0
        tgt_len = tgt.size(1)
        tgt_mask = self.generate_square_subsequent_mask(tgt_len, device)
        tgt_key_padding_mask = tgt == 0
        return src_key_padding_mask, tgt_mask, tgt_key_padding_mask

    def forward(
        self,
        src: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
        tgt: torch.Tensor,
    ) -> torch.Tensor:
        """Teacher-forced forward pass.

        Args:
            src: Either an ``m/z`` token tensor ``(batch, src_len)`` or a tuple
                ``(mz_tokens, intensities)`` of matching shape. When only tokens
                are given, intensities default to ones.
            tgt: Target token tensor ``(batch, tgt_len)`` (decoder input).

        Returns:
            Logits of shape ``(batch, tgt_len, tgt_vocab_size)``.
        """
        if isinstance(src, tuple):
            mz_tokens, intensities = src
        else:
            mz_tokens = src
            intensities = torch.ones_like(src, dtype=torch.float32)

        src_key_padding_mask, tgt_mask, tgt_key_padding_mask = self.create_masks(
            mz_tokens, tgt
        )

        # Source pipeline: (batch, src_len) -> (src_len, batch, d_model)
        src_emb = self.src_embedding(mz_tokens, intensities)
        src_emb = src_emb * math.sqrt(self.d_model)
        src_emb = src_emb.transpose(0, 1)
        src_emb = self.src_pos_encoder(src_emb)
        if self.peak_relationship_encoder is not None:
            src_emb = self.peak_relationship_encoder(src_emb, src_key_padding_mask)

        memory = self.transformer_encoder(src_emb, src_key_padding_mask=src_key_padding_mask)

        # Target pipeline.
        tgt = tgt.transpose(0, 1)
        tgt_emb = self.tgt_embedding(tgt) * math.sqrt(self.d_model)
        tgt_emb = self.tgt_pos_encoder(tgt_emb)

        output = self.transformer_decoder(
            tgt_emb,
            memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=src_key_padding_mask,
        )

        output = self.output_projection(output)
        return output.transpose(0, 1)

    def encode(
        self, mz_tokens: torch.Tensor, intensities: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode the source once (for cached greedy/beam decoding).

        Args:
            mz_tokens: ``m/z`` tokens of shape ``(batch, src_len)``.
            intensities: Intensities of shape ``(batch, src_len)``.

        Returns:
            ``(memory, src_key_padding_mask)``.
        """
        src_key_padding_mask = mz_tokens == 0
        src_emb = self.src_embedding(mz_tokens, intensities)
        src_emb = src_emb * math.sqrt(self.d_model)
        src_emb = src_emb.transpose(0, 1)
        src_emb = self.src_pos_encoder(src_emb)
        if self.peak_relationship_encoder is not None:
            src_emb = self.peak_relationship_encoder(src_emb, src_key_padding_mask)
        memory = self.transformer_encoder(src_emb, src_key_padding_mask=src_key_padding_mask)
        return memory, src_key_padding_mask

    def decode(
        self,
        memory: torch.Tensor,
        src_key_padding_mask: torch.Tensor,
        tgt_tokens: torch.Tensor,
    ) -> torch.Tensor:
        """Decode a single step given precomputed encoder ``memory``.

        Args:
            memory: Encoder output of shape ``(src_len, batch, d_model)``.
            src_key_padding_mask: Source padding mask ``(batch, src_len)``.
            tgt_tokens: Tokens generated so far ``(batch, cur_len)``.

        Returns:
            Logits for the last position of shape ``(batch, tgt_vocab_size)``.
        """
        device = memory.device
        tgt_len = tgt_tokens.size(1)
        tgt_mask = self.generate_square_subsequent_mask(tgt_len, device)
        tgt_key_padding_mask = tgt_tokens == 0

        tgt_emb = self.tgt_embedding(tgt_tokens.transpose(0, 1)) * math.sqrt(self.d_model)
        tgt_emb = self.tgt_pos_encoder(tgt_emb)

        output = self.transformer_decoder(
            tgt_emb,
            memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=src_key_padding_mask,
        )
        logits = self.output_projection(output)  # (tgt_len, batch, vocab)
        return logits[-1]  # (batch, vocab)
