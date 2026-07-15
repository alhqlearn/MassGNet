"""Convert dense intensity vectors into the model's token/intensity tensors.

A spectrum is stored densely (one slot per ``m/z``), but the transformer
consumes a *sequence* of the strongest peaks: the ``m/z`` values act as source
tokens and their intensities feed the intensity-gated embedding. This module
turns one representation into the other, both per-sample and (much faster)
per-batch via NumPy.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import torch

ParameterDict = Dict[str, Any]


class SpectrumUtils:
    """Vectorised helpers that turn intensity vectors into ordered peak lists."""

    @staticmethod
    def get_ordered_bins_with_intensities(
        parameter_dict: ParameterDict, intensity_vector: List[float]
    ) -> Tuple[List[int], List[float]]:
        """Convert one intensity vector into ordered ``(m/z, intensity)`` pairs.

        Peaks are sorted by descending intensity, zero peaks are dropped, and
        the result is padded/truncated to ``src_max_length``.

        Args:
            parameter_dict: Config providing ``src_max_length`` and
                ``src_vocab_size``.
            intensity_vector: Dense per-``m/z`` intensities.

        Returns:
            A tuple ``(mz_list, intensity_list)``, each of length
            ``src_max_length``.
        """
        src_max_length = parameter_dict["src_max_length"]
        src_vocab_size = parameter_dict["src_vocab_size"]

        peak_list: List[Tuple[int, float]] = []
        for i in range(src_vocab_size - 1):
            peak_list.append((i + 1, intensity_vector[i]))
        peak_list.sort(key=lambda x: x[1], reverse=True)

        mz_list: List[int] = []
        intensity_list: List[float] = []
        for i in range(src_vocab_size - 1):
            if peak_list[i][1] > 0:
                mz_list.append(peak_list[i][0])
                intensity_list.append(peak_list[i][1])

        if len(mz_list) < src_max_length:
            padding_length = src_max_length - len(mz_list)
            mz_list = mz_list + [0] * padding_length
            intensity_list = intensity_list + [0.0] * padding_length
        elif len(mz_list) > src_max_length:
            mz_list = mz_list[:src_max_length]
            intensity_list = intensity_list[:src_max_length]

        return mz_list, intensity_list

    @staticmethod
    def get_ordered_bins(
        parameter_dict: ParameterDict, intensity_vector: List[float]
    ) -> List[int]:
        """Return only the ordered ``m/z`` bins (intensities discarded)."""
        mz_list, _ = SpectrumUtils.get_ordered_bins_with_intensities(
            parameter_dict, intensity_vector
        )
        return mz_list

    @staticmethod
    def batch_get_ordered_bins_with_intensities(
        parameter_dict: ParameterDict, intensity_vectors: List[List[float]]
    ) -> Tuple[torch.LongTensor, torch.FloatTensor]:
        """Vectorised batch conversion of spectra directly into tensors.

        This replaces a per-sample Python loop with NumPy sorting/gathering and
        is roughly 5-10x faster for typical batch sizes.

        Args:
            parameter_dict: Config providing ``src_max_length`` and
                ``src_vocab_size``.
            intensity_vectors: A list of dense intensity vectors.

        Returns:
            A tuple ``(mz_tensor, intensity_tensor)`` of shape
            ``(batch_size, src_max_length)`` with dtypes ``long`` and ``float``.
        """
        src_max_length = parameter_dict["src_max_length"]
        src_vocab_size = parameter_dict["src_vocab_size"]
        batch_size = len(intensity_vectors)

        # Convert to a NumPy array for vectorised sorting.
        arr = np.array(intensity_vectors, dtype=np.float32)  # (B, max_mz)
        # Only keep the first ``src_vocab_size - 1`` bins.
        if arr.shape[1] >= src_vocab_size - 1:
            arr = arr[:, : src_vocab_size - 1]

        # m/z indices: 1 .. src_vocab_size - 1
        mz_indices = np.arange(1, arr.shape[1] + 1, dtype=np.int64)  # (V-1,)

        # Sort each row by descending intensity.
        sorted_idx = np.argsort(-arr, axis=1)  # (B, V-1)

        batch_idx = np.arange(batch_size)[:, None]  # (B, 1)
        sorted_intensities = arr[batch_idx, sorted_idx]  # (B, V-1)
        sorted_mz = mz_indices[sorted_idx]  # (B, V-1)

        # Zero-intensity peaks must not become tokens.
        nonzero_mask = sorted_intensities > 0  # (B, V-1)

        mz_out = np.zeros((batch_size, src_max_length), dtype=np.int64)
        int_out = np.zeros((batch_size, src_max_length), dtype=np.float32)

        for i in range(batch_size):
            nz = nonzero_mask[i]
            nz_count = int(nz.sum())
            take = min(nz_count, src_max_length)
            mz_out[i, :take] = sorted_mz[i, :take]
            int_out[i, :take] = sorted_intensities[i, :take]

        return torch.from_numpy(mz_out), torch.from_numpy(int_out)
