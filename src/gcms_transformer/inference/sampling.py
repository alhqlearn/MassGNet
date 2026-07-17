"""Fast parallel top-k stochastic sampler.

Draws ``num_samples`` independent top-k samples per spectrum in a **single**
decoder pass (rather than one pass per sample) by tiling the encoder ``memory``
``num_samples`` times along the batch dimension. This is the sampling stage
that feeds the frequency/formula/MW reranker in
:mod:`gcms_transformer.evaluation.topk_rerank`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, List, Optional

from ..config import ParameterDict
from ..data.spectrum import SpectrumUtils
from ..data.structures import EISpectrum
from ..data.tokenizer import SmilesTokenizer
from ..utils.performance import amp_context, get_amp_dtype

if TYPE_CHECKING:  # Heavy imports kept out of module import time.
    import torch


def detokenize_sample(token_tensor: "torch.Tensor", tokenizer: SmilesTokenizer) -> str:
    """Detokenize a single sample tensor to a bare SMILES string.

    Keeps only the text before the first ``[SEP]`` and removes whitespace and
    the special ``[CLS]``/``[SEP]``/``[PAD]`` markers.

    Args:
        token_tensor: A 1-D tensor of token ids for one generated sequence.
        tokenizer: The tokenizer used to map ids back to text.

    Returns:
        The cleaned SMILES string (possibly empty).
    """
    decoded = tokenizer.detokenize(token_tensor).split("[SEP]")
    return (
        decoded[0]
        .replace(" ", "")
        .replace("[CLS]", "")
        .replace("[SEP]", "")
        .replace("[PAD]", "")
    )


class TopKSampler:
    """Draw multiple top-k samples per spectrum efficiently.

    Args:
        model: A trained :class:`ImprovedTransformer` (or a
            :class:`torch.nn.DataParallel` wrapper around one).
        parameter_dict: Configuration providing target-length and special-token
            indices (``tgt_max_length``, ``tgt_start_token_index``,
            ``tgt_end_token_index``, ``tgt_padding_token_index``).
        tokenizer: Tokenizer for detokenizing sampled sequences.
    """

    def __init__(
        self,
        model: "torch.nn.Module",
        parameter_dict: ParameterDict,
        tokenizer: SmilesTokenizer,
    ) -> None:
        import torch.nn as nn

        self.parameter_dict = parameter_dict
        self.tokenizer = tokenizer
        # Unwrap DataParallel so we can call encode/decode directly.
        self._raw = model.module if isinstance(model, nn.DataParallel) else model
        self._device = next(self._raw.parameters()).device

        self.max_tgt_len: int = parameter_dict["tgt_max_length"]
        self.start_token: int = parameter_dict["tgt_start_token_index"]
        self.end_token: int = parameter_dict.get("tgt_end_token_index", 4)
        self.pad_token: int = parameter_dict.get("tgt_padding_token_index", 0)

    def sample_batch(
        self,
        spectra_batch: List[EISpectrum],
        num_samples: int,
        sampling_top_k: int,
        temperature: float,
        step_pbar: Optional[object] = None,
    ) -> "torch.Tensor":
        """Sample ``num_samples`` sequences for each spectrum in one pass.

        Args:
            spectra_batch: A list of ``B`` spectra (all non-``None``).
            num_samples: Number of samples ``N`` to draw per spectrum.
            sampling_top_k: Vocabulary top-k filter applied before sampling.
            temperature: Softmax temperature (``>0``; higher = more diverse).
            step_pbar: Optional progress bar updated once per decoder step.

        Returns:
            A ``LongTensor`` of shape ``(B, num_samples, max_tgt_len)``.
        """
        import torch
        import torch.nn.functional as F

        device = self._device
        batch_size = len(spectra_batch)
        n = num_samples
        bn = batch_size * n

        intensity_vectors = [spec.intensity_vector for spec in spectra_batch]
        mz_values, intensities = SpectrumUtils.batch_get_ordered_bins_with_intensities(
            self.parameter_dict, intensity_vectors
        )
        mz_values = mz_values.to(device, non_blocking=True)
        intensities = intensities.to(device, non_blocking=True)

        amp_dtype = get_amp_dtype(device)
        self._raw.eval()
        with torch.no_grad():
            with amp_context(device, amp_dtype):
                memory, src_key_padding_mask = self._raw.encode(mz_values, intensities)

            # Tile encoder outputs N times along the batch dimension.
            # memory: (src_len, B, d_model) -> (src_len, B*N, d_model)
            memory = memory.repeat_interleave(n, dim=1).contiguous()
            # mask: (B, src_len) -> (B*N, src_len)
            src_key_padding_mask = src_key_padding_mask.repeat_interleave(
                n, dim=0
            ).contiguous()

            outputs = torch.full(
                (bn, self.max_tgt_len), self.pad_token, dtype=torch.long, device=device
            )
            outputs[:, 0] = self.start_token
            finished = torch.zeros(bn, dtype=torch.bool, device=device)

            inv_temp = 1.0 / max(float(temperature), 1e-6)

            for i in range(1, self.max_tgt_len):
                if bool(finished.all().item()):
                    if step_pbar is not None:
                        step_pbar.update(self.max_tgt_len - i)
                    break

                tgt = outputs[:, :i]
                with amp_context(device, amp_dtype):
                    logits = self._raw.decode(memory, src_key_padding_mask, tgt)

                logits_f = logits.float() * inv_temp
                top_vals, top_idx = logits_f.topk(sampling_top_k, dim=-1)
                top_probs = F.softmax(top_vals, dim=-1)
                sampled = torch.multinomial(top_probs, 1).squeeze(-1)
                next_tokens = top_idx.gather(1, sampled.unsqueeze(-1)).squeeze(-1)

                next_tokens = torch.where(
                    finished,
                    torch.full_like(next_tokens, self.pad_token),
                    next_tokens,
                )
                outputs[:, i] = next_tokens
                finished |= next_tokens == self.end_token

                if step_pbar is not None:
                    step_pbar.update(1)

        return outputs.view(batch_size, n, self.max_tgt_len)

    def sample_dataset(
        self,
        spectra: List[Optional[EISpectrum]],
        batch_size: int,
        num_samples: int,
        sampling_top_k: int,
        temperature: float,
        show_progress: bool = True,
    ) -> List[List[str]]:
        """Run the sampler over an entire dataset.

        Spectra that failed to parse (``None``) yield lists of empty strings so
        that output row alignment with the input CSV is preserved.

        Args:
            spectra: Per-row spectra; ``None`` marks an unparseable row.
            batch_size: Number of spectra per encoder pass (outer batch).
            num_samples: Samples to draw per spectrum.
            sampling_top_k: Vocabulary top-k filter.
            temperature: Softmax temperature.
            show_progress: Whether to display tqdm progress bars if available.

        Returns:
            One list of ``num_samples`` SMILES strings per input spectrum.
        """
        pbar_factory = _get_pbar_factory(show_progress)

        n_spectra = len(spectra)
        all_samples: List[List[str]] = [[] for _ in range(n_spectra)]
        starts = list(range(0, n_spectra, batch_size))

        for start in pbar_factory(starts, desc="Sampling (batches)", unit="batch"):
            batch = spectra[start : start + batch_size]
            valid_indices = [i for i, s in enumerate(batch) if s is not None]

            if not valid_indices:
                for i in range(len(batch)):
                    all_samples[start + i] = ["" for _ in range(num_samples)]
                continue

            valid_spectra = [batch[i] for i in valid_indices]

            step_pbar = _make_step_pbar(
                show_progress, self.max_tgt_len - 1, len(valid_spectra), num_samples
            )
            out = self.sample_batch(
                valid_spectra,
                num_samples=num_samples,
                sampling_top_k=sampling_top_k,
                temperature=temperature,
                step_pbar=step_pbar,
            )
            if step_pbar is not None:
                step_pbar.close()

            out_cpu = out.cpu()
            for j, valid_index in enumerate(valid_indices):
                all_samples[start + valid_index] = [
                    detokenize_sample(out_cpu[j, s_idx], self.tokenizer)
                    for s_idx in range(num_samples)
                ]
            for i in range(len(batch)):
                if i not in valid_indices:
                    all_samples[start + i] = ["" for _ in range(num_samples)]

        return all_samples


def _get_pbar_factory(show_progress: bool):
    """Return an iterable wrapper (tqdm if available, else identity)."""
    if show_progress:
        try:
            from tqdm.auto import tqdm

            return lambda it, **kw: tqdm(it, **kw)
        except ImportError:
            pass
    return lambda it, **kw: it


def _make_step_pbar(
    show_progress: bool, total: int, batch: int, num_samples: int
) -> Optional[object]:
    """Create a per-step progress bar for the decoder loop, if possible."""
    if not show_progress:
        return None
    try:
        from tqdm.auto import tqdm

        return tqdm(
            total=total,
            desc=f"  decoder steps (B={batch}xN={num_samples})",
            leave=False,
            unit="step",
        )
    except ImportError:
        return None
