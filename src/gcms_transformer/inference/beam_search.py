"""Batched beam search decoding and top-k accuracy evaluation.

Beam search keeps the ``beam_width`` highest-scoring partial hypotheses at each
step, applies a length penalty on completion, and returns the ranked candidates.
The source spectrum is encoded once and its ``memory`` is broadcast across beams.
:func:`evaluate_beam_search` runs this over a dataset split and reports top-1..
top-k accuracy plus best-of-beam Tanimoto similarity.
"""

from __future__ import annotations

import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import mlflow
except ImportError:  # pragma: no cover - MLflow is optional at inference time.
    mlflow = None  # type: ignore[assignment]

from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem

from ..data.batching import BatchGenerator
from ..data.spectrum import SpectrumUtils
from ..data.structures import EISpectrum
from ..data.tokenizer import SmilesTokenizer
from ..models.transformer import ImprovedTransformer
from ..utils.performance import amp_context, get_amp_dtype

ParameterDict = Dict[str, Any]

#: Score assigned to "dead" beams so they are never selected.
_NEG_INF = -1e9


def _encode_source(
    model: nn.Module,
    parameter_dict: ParameterDict,
    spectra_batch: List[EISpectrum],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Encode a batch of spectra once for beam search (vectorised + AMP)."""
    raw = model.module if isinstance(model, nn.DataParallel) else model

    intensity_vectors = [spec.intensity_vector for spec in spectra_batch]
    mz_values, intensities = SpectrumUtils.batch_get_ordered_bins_with_intensities(
        parameter_dict, intensity_vectors
    )
    mz_values = mz_values.to(device, non_blocking=True)
    intensities = intensities.to(device, non_blocking=True)

    amp_dtype = get_amp_dtype(device)
    with amp_context(device, amp_dtype):
        memory, src_key_padding_mask = raw.encode(mz_values, intensities)
    return memory, src_key_padding_mask


def _decode_step(
    model: nn.Module,
    memory: torch.Tensor,
    src_key_padding_mask: torch.Tensor,
    tgt_tokens: torch.Tensor,
) -> torch.Tensor:
    """Run one decoder step and return logits for the last position (AMP)."""
    raw = model.module if isinstance(model, nn.DataParallel) else model
    device = memory.device
    amp_dtype = get_amp_dtype(device)
    with amp_context(device, amp_dtype):
        logits = raw.decode(memory, src_key_padding_mask, tgt_tokens)
    return logits


def beam_search_decoding_batch(
    model: nn.Module,
    parameter_dict: ParameterDict,
    spectra_batch: List[EISpectrum],
    beam_width: int = 50,
    length_penalty_alpha: float = 0.7,
) -> List[List[Tuple[List[int], float]]]:
    """Batched beam search that encodes the source once, then expands beams.

    Args:
        model: A trained :class:`ImprovedTransformer` (or ``DataParallel`` wrap).
        parameter_dict: Config providing ``tgt_max_length`` and start/end tokens.
        spectra_batch: Spectra to decode.
        beam_width: Number of hypotheses kept per sample.
        length_penalty_alpha: Google-NMT length penalty exponent; higher values
            favour longer sequences.

    Returns:
        For each input sample, a list of ``(token_ids, score)`` hypotheses sorted
        by descending (length-normalised) score, truncated to ``beam_width``.
    """
    max_len = parameter_dict["tgt_max_length"]
    start_tok = parameter_dict["tgt_start_token_index"]
    end_tok = parameter_dict.get("tgt_end_token_index", 4)
    device = next(model.parameters()).device
    batch_size = len(spectra_batch)

    model.eval()
    with torch.no_grad():
        memory, src_mask = _encode_source(model, parameter_dict, spectra_batch, device)

        # Broadcast the encoder memory across beams.
        memory = memory.repeat_interleave(beam_width, dim=1)
        src_mask = src_mask.repeat_interleave(beam_width, dim=0)

        bw = beam_width
        total_beams = batch_size * bw

        alive_seq = torch.full((total_beams, 1), start_tok, dtype=torch.long, device=device)
        alive_scores = torch.zeros(total_beams, device=device)
        # Only the first beam of each sample starts "alive"; the rest are dead
        # until they are populated on the first expansion step.
        alive_scores[~torch.arange(total_beams, device=device).fmod(bw).eq(0)] = _NEG_INF

        finished: List[List[Tuple[List[int], float]]] = [[] for _ in range(batch_size)]
        is_done = [False] * batch_size

        for _step in range(1, max_len):
            if all(is_done):
                break

            logits = _decode_step(model, memory, src_mask, alive_seq)
            log_probs = F.log_softmax(logits.float(), dim=-1)
            vocab_size = log_probs.size(-1)

            next_scores = alive_scores.unsqueeze(-1) + log_probs
            next_scores = next_scores.view(batch_size, bw * vocab_size)

            topk = min(2 * bw, next_scores.size(-1))
            topk_scores, topk_ids = next_scores.topk(topk, dim=-1)

            beam_idx = topk_ids // vocab_size
            token_idx = topk_ids % vocab_size

            batch_offset = torch.arange(batch_size, device=device).unsqueeze(1) * bw
            abs_beam_idx = (beam_idx + batch_offset).view(-1)

            prev_seq = alive_seq[abs_beam_idx]
            new_token = token_idx.view(-1, 1)
            candidate_seq = torch.cat([prev_seq, new_token], dim=-1)
            candidate_scores = topk_scores.view(-1)

            new_alive_seq: List[torch.Tensor] = []
            new_alive_scores: List[torch.Tensor] = []

            for b in range(batch_size):
                if is_done[b]:
                    dummy_seq = torch.full(
                        (bw, candidate_seq.size(1)), 0, dtype=torch.long, device=device
                    )
                    dummy_seq[:, 0] = start_tok
                    new_alive_seq.append(dummy_seq)
                    new_alive_scores.append(torch.full((bw,), _NEG_INF, device=device))
                    continue

                start = b * topk
                end = start + topk
                cand_s = candidate_seq[start:end]
                cand_sc = candidate_scores[start:end]

                alive_s_list: List[torch.Tensor] = []
                alive_sc_list: List[torch.Tensor] = []

                for j in range(cand_s.size(0)):
                    tok = cand_s[j, -1].item()
                    if tok == end_tok:
                        seq_len = cand_s[j].shape[0]
                        lp = ((5 + seq_len) / 6) ** length_penalty_alpha
                        finished[b].append((cand_s[j].cpu().tolist(), cand_sc[j].item() / lp))
                    else:
                        alive_s_list.append(cand_s[j])
                        alive_sc_list.append(cand_sc[j])

                    if len(alive_s_list) >= bw:
                        break

                # Pad the alive set back up to beam_width with dead beams.
                while len(alive_s_list) < bw:
                    pad = torch.full(
                        (candidate_seq.size(1),), 0, dtype=torch.long, device=device
                    )
                    pad[0] = start_tok
                    alive_s_list.append(pad)
                    alive_sc_list.append(torch.tensor(_NEG_INF, device=device))

                new_alive_seq.append(torch.stack(alive_s_list[:bw]))
                new_alive_scores.append(torch.stack(alive_sc_list[:bw]))

                if len(finished[b]) >= bw:
                    is_done[b] = True

            alive_seq = torch.cat(new_alive_seq, dim=0)
            alive_scores = torch.cat(new_alive_scores, dim=0)

        # Flush any still-alive beams at max length into the finished pool.
        for b in range(batch_size):
            for beam in range(bw):
                idx = b * bw + beam
                if alive_scores[idx].item() > -1e8:
                    seq_len = alive_seq[idx].shape[0]
                    lp = ((5 + seq_len) / 6) ** length_penalty_alpha
                    finished[b].append((alive_seq[idx].cpu().tolist(), alive_scores[idx].item() / lp))

        all_candidates: List[List[Tuple[List[int], float]]] = []
        for b in range(batch_size):
            sorted_hyps = sorted(finished[b], key=lambda x: x[1], reverse=True)
            all_candidates.append(sorted_hyps[:beam_width])

    return all_candidates


def _auto_batch_size_for_beam_search(beam_width: int, parameter_dict: ParameterDict) -> int:
    """Estimate a memory-safe beam-search batch size from free GPU memory."""
    if not torch.cuda.is_available():
        return max(1, 4 // beam_width)

    gpu_str = parameter_dict.get("gpu", "cuda:0")
    gpu_id = int(gpu_str.split(":")[-1]) if ":" in gpu_str else 0
    gpu_id = min(gpu_id, torch.cuda.device_count() - 1)

    free, total = torch.cuda.mem_get_info(gpu_id)

    d_model = parameter_dict.get("d_model", 512)
    src_len = parameter_dict.get("src_max_length", 300)
    tgt_len = parameter_dict.get("tgt_max_length", 300)
    n_layers = parameter_dict.get("n_encoder_layer", 8) + parameter_dict.get("n_decoder_layer", 8)
    n_heads = parameter_dict.get("n_heads", 8)

    attn_bytes = beam_width * n_heads * tgt_len * src_len * 4 * n_layers
    embed_bytes = beam_width * (src_len + tgt_len) * d_model * 4 * 3
    per_sample_bytes = attn_bytes + embed_bytes

    reserved = 3 * (1024 ** 3)
    usable = max(free - reserved, 256 * (1024 ** 2))

    effective_bs = max(1, int(usable / per_sample_bytes))
    effective_bs = min(effective_bs, 16)

    print(
        f"[BeamSearch] Auto batch size: {effective_bs} "
        f"(GPU {gpu_id}: {free / (1024 ** 3):.1f}GB free / {total / (1024 ** 3):.1f}GB total, "
        f"beam_width: {beam_width}, est. {per_sample_bytes / (1024 ** 2):.0f}MB/sample)"
    )
    return effective_bs


def evaluate_beam_search(
    parameter_dict: ParameterDict,
    subset: str = "test",
    beam_width: int = 50,
    max_top_k: int = 50,
    model_path_override: Optional[str] = None,
    length_penalty_alpha: float = 0.7,
    batch_size_override: Optional[int] = None,
) -> Dict[str, Any]:
    """Evaluate a trained model with beam search and report top-k accuracy.

    Args:
        parameter_dict: Config; must include ``model_name`` and the ``*_dataset``
            keys used to locate the evaluation split.
        subset: ``"test"`` or ``"validation"``.
        beam_width: Beam width; must be ``>= max_top_k``.
        max_top_k: Highest ``k`` for which top-k accuracy is reported.
        model_path_override: Explicit checkpoint path; defaults to
            ``model/<model_name>/model.to``.
        length_penalty_alpha: Length-penalty exponent.
        batch_size_override: Force a beam-search batch size (else auto-estimated).

    Returns:
        A dict with ``top_k_accuracies``, ``mean_best_tanimoto``,
        ``total_evaluated`` and the detailed ``results_df``.
    """
    assert beam_width >= max_top_k, "beam_width must be >= max_top_k"

    print(f"\n{'=' * 80}")
    print(f"BEAM SEARCH EVALUATION  (beam={beam_width}, top-1..top-{max_top_k})")
    print(f"{'=' * 80}")

    if torch.cuda.is_available():
        device = torch.device(parameter_dict.get("gpu", "cuda:0"))
        torch.cuda.empty_cache()
    else:
        device = torch.device("cpu")
    print(f"[BeamSearch] Device: {device}")

    model = ImprovedTransformer(parameter_dict).to(device)
    if model_path_override:
        model_path = Path(model_path_override)
    else:
        model_path = Path.cwd() / "model" / parameter_dict["model_name"] / "model.to"

    state_dict = torch.load(model_path, map_location=device)
    clean = OrderedDict()
    for key, value in state_dict.items():
        clean[key[7:] if key.startswith("module.") else key] = value
    model.load_state_dict(clean)
    model.eval()
    print(f"[BeamSearch] Model loaded from {model_path}")

    batch_size = batch_size_override or _auto_batch_size_for_beam_search(beam_width, parameter_dict)
    print(f"[BeamSearch] Effective batch size: {batch_size}")

    eval_param = parameter_dict.copy()
    for key in ("train_dataset", "validation_dataset", "test_dataset"):
        if key not in eval_param:
            eval_param[key] = parameter_dict.get(
                "finetune_dataset", parameter_dict.get("train_dataset", "")
            )
    eval_param["batch_size"] = batch_size

    evaluation_dataset = eval_param.get(f"{subset}_dataset", eval_param.get("finetune_dataset", ""))
    bg = BatchGenerator(eval_param, dataset=evaluation_dataset, subset=subset)
    tokenizer = SmilesTokenizer(eval_param)

    total_samples = bg.get_set_size()
    print(f"[BeamSearch] Evaluating {total_samples} samples from '{subset}' set")

    results: Dict[str, List[Any]] = {"true_smiles": [], "true_canonical": []}
    for rank in range(1, max_top_k + 1):
        results[f"pred_rank_{rank}"] = []
        results[f"pred_rank_{rank}_score"] = []

    hit_at_k = np.zeros(max_top_k, dtype=np.int64)
    total_evaluated = 0
    tanimoto_best: List[float] = []
    start_time = time.time()

    for batch_i, measurements_batch in enumerate(bg.next_batch()):
        true_smiles = [m.compound_smiles for m in measurements_batch]
        spectra = [m.spectrum for m in measurements_batch]
        cur_bs = len(spectra)

        all_candidates = beam_search_decoding_batch(
            model, eval_param, spectra, beam_width=beam_width,
            length_penalty_alpha=length_penalty_alpha,
        )

        for s in range(cur_bs):
            true_mol = Chem.MolFromSmiles(true_smiles[s])
            if true_mol is None:
                continue
            true_canon = Chem.MolToSmiles(true_mol, canonical=True, isomericSmiles=False)

            results["true_smiles"].append(true_smiles[s])
            results["true_canonical"].append(true_canon)

            found_match = False
            best_tani = 0.0
            candidates = all_candidates[s]

            for rank in range(max_top_k):
                if rank < len(candidates):
                    token_ids, score = candidates[rank]
                    pred_str = tokenizer.detokenize(torch.LongTensor(token_ids)).split("[SEP]")
                    pred_smi = (
                        pred_str[0].replace(" ", "").replace("[CLS]", "")
                        .replace("[SEP]", "").replace("[PAD]", "")
                    )
                    results[f"pred_rank_{rank + 1}"].append(pred_smi)
                    results[f"pred_rank_{rank + 1}_score"].append(round(score, 4))

                    if not found_match:
                        pred_mol = Chem.MolFromSmiles(pred_smi)
                        if pred_mol is not None:
                            pred_canon = Chem.MolToSmiles(
                                pred_mol, canonical=True, isomericSmiles=False
                            )
                            if pred_canon == true_canon:
                                found_match = True
                                for r in range(rank, max_top_k):
                                    hit_at_k[r] += 1
                            try:
                                fp_t = AllChem.GetMorganFingerprintAsBitVect(true_mol, 2)
                                fp_p = AllChem.GetMorganFingerprintAsBitVect(pred_mol, 2)
                                best_tani = max(
                                    best_tani, DataStructs.FingerprintSimilarity(fp_t, fp_p)
                                )
                            except Exception:
                                pass
                else:
                    results[f"pred_rank_{rank + 1}"].append("")
                    results[f"pred_rank_{rank + 1}_score"].append(0.0)

            tanimoto_best.append(best_tani)
            total_evaluated += 1

        elapsed = time.time() - start_time
        processed = (batch_i + 1) * batch_size
        if processed <= total_samples:
            pct = 100 * processed / total_samples
            rate = processed / max(elapsed, 1)
            eta = (total_samples - processed) / max(rate, 0.01)
            print(
                f"[BeamSearch] {pct:.1f}% | {processed}/{total_samples} | "
                f"{rate:.1f} samples/s | ETA: {eta / 60:.1f}min"
            )

    total_time = time.time() - start_time

    top_k_accuracies = {
        k: round(100.0 * hit_at_k[k - 1] / max(total_evaluated, 1), 4)
        for k in range(1, max_top_k + 1)
    }
    mean_best_tanimoto = float(np.mean(tanimoto_best)) if tanimoto_best else 0.0

    analysis_path = Path.cwd() / "model" / parameter_dict["model_name"] / "analysis"
    analysis_path.mkdir(parents=True, exist_ok=True)

    results_df = pd.DataFrame(results)
    results_df.to_excel(
        analysis_path / f"beam_search_{subset}_beam{beam_width}_detailed.xlsx", index=False
    )

    summary_lines = [
        "Beam Search Evaluation Summary",
        "=" * 50,
        f"Subset: {subset}",
        f"Beam width: {beam_width}",
        f"Total evaluated: {total_evaluated}",
        f"Evaluation time: {total_time / 60:.1f} min",
        f"Mean best Tanimoto (top-{max_top_k}): {mean_best_tanimoto:.4f}",
        "",
        "Top-K Accuracies:",
        "-" * 30,
    ]
    summary_lines += [f"  Top-{k:>2d}: {acc:.2f}%" for k, acc in top_k_accuracies.items()]
    summary_text = "\n".join(summary_lines)
    print(f"\n{summary_text}")

    summary_file = analysis_path / f"beam_search_{subset}_beam{beam_width}_summary.txt"
    with open(summary_file, "w", encoding="utf-8") as handle:
        handle.write(summary_text)

    pd.DataFrame(
        {"top_k": list(top_k_accuracies.keys()), "accuracy_pct": list(top_k_accuracies.values())}
    ).to_csv(analysis_path / f"beam_search_{subset}_beam{beam_width}_topk_accuracy.csv", index=False)

    if mlflow is not None:
        try:
            active_run = mlflow.active_run()
            should_end = active_run is None
            if should_end:
                mlflow.start_run(run_name=f"beam_eval_{subset}_beam{beam_width}")
            for k, acc in top_k_accuracies.items():
                mlflow.log_metric(f"beam_{subset}_top_{k}", acc)
            mlflow.log_metric(f"beam_{subset}_mean_best_tanimoto", mean_best_tanimoto)
            mlflow.log_metric(f"beam_{subset}_eval_time_min", total_time / 60)
            mlflow.log_artifact(str(summary_file))
            if should_end:
                mlflow.end_run()
        except Exception:
            pass

    print(f"\n[BeamSearch] Results saved to {analysis_path}")
    return {
        "top_k_accuracies": top_k_accuracies,
        "mean_best_tanimoto": mean_best_tanimoto,
        "total_evaluated": total_evaluated,
        "results_df": results_df,
    }
