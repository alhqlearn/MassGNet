"""Autoregressive decoders with source caching.

Both decoders encode the source spectrum **once** and then generate the SMILES
token-by-token, reusing the cached encoder ``memory`` at every step. This is
roughly ``tgt_max_length`` times cheaper than re-running the full forward pass
per step.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data.spectrum import SpectrumUtils
from ..data.structures import EISpectrum
from ..models.transformer import ImprovedTransformer
from ..utils.performance import amp_context, get_amp_dtype

ParameterDict = Dict[str, Any]


def _prepare_source(
    parameter_dict: ParameterDict, spectra_batch: List[EISpectrum], device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Vectorise a batch of spectra into ``(mz, intensities)`` device tensors."""
    intensity_vectors = [spec.intensity_vector for spec in spectra_batch]
    mz_values, intensities = SpectrumUtils.batch_get_ordered_bins_with_intensities(
        parameter_dict, intensity_vectors
    )
    return (
        mz_values.to(device, non_blocking=True),
        intensities.to(device, non_blocking=True),
    )


def greedy_decoding_run(
    model: ImprovedTransformer, parameter_dict: ParameterDict, spectra_batch: List[EISpectrum]
) -> torch.LongTensor:
    """Greedy (argmax) decoding with source caching.

    Args:
        model: A trained :class:`ImprovedTransformer` (or ``DataParallel`` wrap).
        parameter_dict: Config providing ``tgt_max_length`` and the start/end
            token indices.
        spectra_batch: The spectra to decode.

    Returns:
        A ``(batch, tgt_max_length)`` LongTensor of generated token indices.
    """
    max_tgt_len = parameter_dict["tgt_max_length"]
    batch_size = len(spectra_batch)

    raw = model.module if isinstance(model, nn.DataParallel) else model
    device = next(raw.parameters()).device

    mz_values, intensities = _prepare_source(parameter_dict, spectra_batch, device)

    start_token = parameter_dict["tgt_start_token_index"]
    end_token = parameter_dict.get("tgt_end_token_index", 4)

    outputs = torch.full((batch_size, max_tgt_len), 0, dtype=torch.long, device=device)
    outputs[:, 0] = start_token
    finished = torch.zeros(batch_size, dtype=torch.bool, device=device)

    amp_dtype = get_amp_dtype(device)

    raw.eval()
    with torch.no_grad():
        with amp_context(device, amp_dtype):
            memory, src_key_padding_mask = raw.encode(mz_values, intensities)

        for i in range(1, max_tgt_len):
            if finished.all():
                break
            tgt = outputs[:, :i]
            with amp_context(device, amp_dtype):
                logits = raw.decode(memory, src_key_padding_mask, tgt)
            next_tokens = logits.argmax(dim=-1)
            outputs[:, i] = next_tokens
            finished |= next_tokens == end_token

    return outputs


def top_k_sampling_run(
    model: ImprovedTransformer,
    parameter_dict: ParameterDict,
    spectra_batch: List[EISpectrum],
    top_k: int = 5,
) -> Tuple[torch.LongTensor, List[List[float]]]:
    """Top-k sampling with source caching and temperature scaling.

    At each step the top-``k`` tokens are taken; the next token is sampled from
    the temperature-scaled distribution while the reported probability comes
    from the un-scaled distribution.

    Args:
        model: A trained :class:`ImprovedTransformer` (or ``DataParallel`` wrap).
        parameter_dict: Config providing ``tgt_max_length``, ``tgt_start_token_index``
            and optional ``temperature``.
        spectra_batch: The spectra to decode.
        top_k: Number of candidate tokens to sample from at each step.

    Returns:
        ``(outputs, outputs_probs)`` where ``outputs`` is a
        ``(batch, tgt_max_length)`` LongTensor and ``outputs_probs`` holds the
        per-token probabilities.
    """
    max_tgt_len = parameter_dict["tgt_max_length"]
    batch_size = len(spectra_batch)

    raw = model.module if isinstance(model, nn.DataParallel) else model
    device = next(raw.parameters()).device

    mz_values, intensities = _prepare_source(parameter_dict, spectra_batch, device)

    start_token = parameter_dict["tgt_start_token_index"]
    outputs = torch.full((batch_size, max_tgt_len), 0, dtype=torch.long, device=device)
    outputs[:, 0] = start_token
    outputs_probs: List[List[float]] = [
        [1 for _ in range(max_tgt_len)] for _ in range(batch_size)
    ]

    amp_dtype = get_amp_dtype(device)
    temperature = parameter_dict.get("temperature", 1.0)

    raw.eval()
    with torch.no_grad():
        with amp_context(device, amp_dtype):
            memory, src_key_padding_mask = raw.encode(mz_values, intensities)

        for i in range(1, max_tgt_len):
            tgt = outputs[:, :i]
            with amp_context(device, amp_dtype):
                logits = raw.decode(memory, src_key_padding_mask, tgt)

            probs = F.softmax(logits.float(), dim=-1)
            val_norm, _ = probs.topk(top_k, dim=-1)

            temp_probs = F.softmax(logits.float() / temperature, dim=-1)
            val, ix = temp_probs.topk(top_k, dim=-1)

            for j in range(batch_size):
                sampled_idx = torch.multinomial(val[j], 1)
                outputs[j, i] = ix[j, sampled_idx[0]]
                outputs_probs[j][i] = val_norm[j, sampled_idx[0]].item()

    return outputs, outputs_probs
