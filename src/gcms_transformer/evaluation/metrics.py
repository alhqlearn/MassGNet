"""SMILES-based accuracy and similarity metrics.

This module collects the metric utilities used across training and
evaluation. All functions are stateless and operate on RDKit molecules
derived from SMILES strings.

The canonical set of metrics reported by this project is:

``accuracy``
    Percentage of predictions whose canonical (non-isomeric) SMILES matches
    the ground-truth canonical SMILES exactly (a.k.a. top-1 accuracy).
``valid_pct`` / ``invalid_pct``
    Percentage of predictions that RDKit can / cannot parse into a molecule.
``avg_tanimoto``
    Mean Tanimoto similarity between Morgan (radius 2) fingerprints of the
    valid predicted molecules and their targets.
``formula_match_pct``
    Percentage of predictions whose molecular formula matches the target
    (only computed by :func:`compute_greedy_metrics`).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, rdMolDescriptors

from ..config import ParameterDict
from ..data.batching import BatchGenerator
from ..data.tokenizer import SmilesTokenizer
from ..inference.greedy import greedy_decoding_run

__all__ = [
    "canonicalize_smiles",
    "clean_detokenized_smiles",
    "compute_accuracy_from_predictions",
    "compute_validation_metrics",
    "compute_greedy_metrics",
    "run_dual_validation",
]


def canonicalize_smiles(smiles_str: str) -> Tuple[Optional[str], bool]:
    """Canonicalize a SMILES string using RDKit.

    Parameters
    ----------
    smiles_str:
        A (possibly invalid) SMILES string.

    Returns
    -------
    tuple(str | None, bool)
        ``(canonical_smiles, True)`` if the string parses, otherwise
        ``(None, False)``. Canonicalization drops stereochemistry
        (``isomericSmiles=False``) so that stereo-isomers compare equal.
    """
    try:
        mol = Chem.MolFromSmiles(smiles_str)
        if mol is None:
            return None, False
        canonical = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
        return canonical, True
    except Exception:
        return None, False


def clean_detokenized_smiles(detokenized: str) -> str:
    """Strip special tokens and whitespace from a detokenized string.

    The tokenizer emits sequences containing ``[CLS]``, ``[SEP]`` and
    ``[PAD]`` markers. The generated SMILES is everything up to the first
    ``[SEP]`` with all special tokens and spaces removed.
    """
    first_segment = detokenized.split("[SEP]")[0]
    return (
        first_segment.replace(" ", "")
        .replace("[CLS]", "")
        .replace("[SEP]", "")
        .replace("[PAD]", "")
    )


def compute_accuracy_from_predictions(
    preds_tensor: "torch.Tensor",
    targets_smiles: List[str],
    tokenizer: SmilesTokenizer,
    max_length: int,
) -> Dict[str, float]:
    """Compute metrics directly from a model logit/probability tensor.

    Used for cheap in-loop *training* accuracy where the forward pass has
    already produced a full ``(batch, seq_len, vocab)`` tensor and we simply
    take the arg-max at each position (i.e. teacher-forced predictions rather
    than autoregressive decoding).

    Parameters
    ----------
    preds_tensor:
        Tensor of shape ``(batch, seq_len, vocab_size)``.
    targets_smiles:
        Ground-truth SMILES strings, one per batch element.
    tokenizer:
        Tokenizer used to detokenize the arg-max token ids.
    max_length:
        Unused placeholder kept for signature compatibility.

    Returns
    -------
    dict
        Metric dictionary with ``accuracy``, ``valid_pct``, ``invalid_pct``
        and ``avg_tanimoto`` keys.
    """
    batch_size = preds_tensor.size(0)
    pred_tokens = torch.argmax(preds_tensor, dim=-1)

    pred_smiles = [
        clean_detokenized_smiles(tokenizer.detokenize(pred_tokens[i]))
        for i in range(batch_size)
    ]

    exact_matches = 0
    valid_count = 0
    invalid_count = 0
    tanimoto_sum = 0.0
    tanimoto_count = 0

    for true_smi, pred_smi in zip(targets_smiles, pred_smiles):
        true_canon, true_valid = canonicalize_smiles(true_smi)
        pred_canon, pred_valid = canonicalize_smiles(pred_smi)

        if not true_valid:
            continue

        if pred_valid:
            valid_count += 1
            if true_canon == pred_canon:
                exact_matches += 1

            try:
                true_mol = Chem.MolFromSmiles(true_smi)
                pred_mol = Chem.MolFromSmiles(pred_smi)
                if true_mol and pred_mol:
                    true_fp = AllChem.GetMorganFingerprintAsBitVect(true_mol, 2)
                    pred_fp = AllChem.GetMorganFingerprintAsBitVect(pred_mol, 2)
                    tanimoto = DataStructs.FingerprintSimilarity(true_fp, pred_fp)
                    tanimoto_sum += tanimoto
                    tanimoto_count += 1
            except Exception:
                pass
        else:
            invalid_count += 1

    total = len(targets_smiles)
    return {
        "accuracy": (exact_matches / total * 100) if total > 0 else 0.0,
        "valid_pct": (valid_count / total * 100) if total > 0 else 0.0,
        "invalid_pct": (invalid_count / total * 100) if total > 0 else 0.0,
        "avg_tanimoto": (tanimoto_sum / tanimoto_count) if tanimoto_count > 0 else 0.0,
    }


def compute_validation_metrics(
    model: "torch.nn.Module",
    parameter_dict: ParameterDict,
    tokenizer: SmilesTokenizer,
    device: "torch.device",
    num_samples: int = 100,
) -> Dict[str, float]:
    """Validate the *simulated-only* workflow using greedy decoding.

    Pulls up to ``num_samples`` measurements from the validation split
    (falling back to the training dataset name when no explicit validation
    dataset is configured), runs autoregressive greedy decoding and returns
    the standard metric dictionary. The model is switched to ``eval`` mode for
    the duration and returned to ``train`` mode on exit.
    """
    model.eval()

    validation_dataset = parameter_dict.get(
        "validation_dataset", parameter_dict["train_dataset"]
    )
    bg = BatchGenerator(parameter_dict, dataset=validation_dataset, subset="validation")

    all_measurements: List = []
    for batch in bg.next_batch():
        all_measurements.extend(batch)
        if len(all_measurements) >= num_samples:
            break

    if len(all_measurements) > num_samples:
        all_measurements = np.random.choice(
            all_measurements, size=num_samples, replace=False
        ).tolist()

    exact_matches = 0
    valid_count = 0
    invalid_count = 0
    tanimoto_sum = 0.0
    tanimoto_count = 0

    with torch.no_grad():
        true_smiles = [m.compound_smiles for m in all_measurements]
        spectra = [m.spectrum for m in all_measurements]

        pred_tokenized = greedy_decoding_run(model, parameter_dict, spectra)

        for k in range(len(spectra)):
            pred_smi = clean_detokenized_smiles(tokenizer.detokenize(pred_tokenized[k]))
            true_smi = true_smiles[k]

            true_canon, true_valid = canonicalize_smiles(true_smi)
            pred_canon, pred_valid = canonicalize_smiles(pred_smi)

            if not true_valid:
                continue

            if pred_valid:
                valid_count += 1
                if true_canon == pred_canon:
                    exact_matches += 1

                try:
                    true_mol = Chem.MolFromSmiles(true_smi)
                    pred_mol = Chem.MolFromSmiles(pred_smi)
                    if true_mol and pred_mol:
                        true_fp = AllChem.GetMorganFingerprintAsBitVect(true_mol, 2)
                        pred_fp = AllChem.GetMorganFingerprintAsBitVect(pred_mol, 2)
                        tanimoto = DataStructs.FingerprintSimilarity(true_fp, pred_fp)
                        tanimoto_sum += tanimoto
                        tanimoto_count += 1
                except Exception:
                    pass
            else:
                invalid_count += 1

    model.train()

    total = len(all_measurements)
    return {
        "accuracy": (exact_matches / total * 100) if total > 0 else 0.0,
        "valid_pct": (valid_count / total * 100) if total > 0 else 0.0,
        "invalid_pct": (invalid_count / total * 100) if total > 0 else 0.0,
        "avg_tanimoto": (tanimoto_sum / tanimoto_count) if tanimoto_count > 0 else 0.0,
    }


def compute_greedy_metrics(
    model: "torch.nn.Module",
    parameter_dict: ParameterDict,
    tokenizer: SmilesTokenizer,
    measurements: List,
    device: "torch.device",
) -> Dict[str, float]:
    """Run greedy decoding over an explicit list of measurements.

    This is the validation primitive used by the *combined* (sim + real)
    workflow. Unlike :func:`compute_validation_metrics` it takes an
    already-loaded list of measurements (so the caller controls exactly which
    real / simulated samples are scored) and additionally reports
    ``formula_match_pct``.

    Returns
    -------
    dict
        Metric dictionary with ``accuracy``, ``valid_pct``, ``invalid_pct``,
        ``avg_tanimoto`` and ``formula_match_pct`` keys.
    """
    if not measurements:
        return {
            "accuracy": 0.0,
            "valid_pct": 0.0,
            "invalid_pct": 0.0,
            "avg_tanimoto": 0.0,
            "formula_match_pct": 0.0,
        }

    model_for_eval = (
        model.module if isinstance(model, torch.nn.DataParallel) else model
    )
    model_for_eval.eval()

    exact_matches = 0
    valid_count = 0
    invalid_count = 0
    formula_matches = 0
    tanimoto_sum = 0.0
    tanimoto_count = 0

    batch_size = parameter_dict["batch_size"]
    with torch.no_grad():
        for start in range(0, len(measurements), batch_size):
            batch = measurements[start : min(start + batch_size, len(measurements))]
            true_smiles = [m.compound_smiles for m in batch]
            spectra = [m.spectrum for m in batch]

            pred_tokens = greedy_decoding_run(model_for_eval, parameter_dict, spectra)

            for k in range(len(spectra)):
                pred_smi = clean_detokenized_smiles(tokenizer.detokenize(pred_tokens[k]))
                true_smi = true_smiles[k]

                true_canon, true_valid = canonicalize_smiles(true_smi)
                pred_canon, pred_valid = canonicalize_smiles(pred_smi)

                if not true_valid:
                    continue

                if pred_valid:
                    valid_count += 1
                    if true_canon == pred_canon:
                        exact_matches += 1

                    try:
                        true_mol = Chem.MolFromSmiles(true_smi)
                        pred_mol = Chem.MolFromSmiles(pred_smi)
                        if true_mol and pred_mol:
                            true_formula = rdMolDescriptors.CalcMolFormula(true_mol)
                            pred_formula = rdMolDescriptors.CalcMolFormula(pred_mol)
                            if true_formula == pred_formula:
                                formula_matches += 1

                            true_fp = AllChem.GetMorganFingerprintAsBitVect(true_mol, 2)
                            pred_fp = AllChem.GetMorganFingerprintAsBitVect(pred_mol, 2)
                            tanimoto = DataStructs.FingerprintSimilarity(true_fp, pred_fp)
                            tanimoto_sum += tanimoto
                            tanimoto_count += 1
                    except Exception:
                        pass
                else:
                    invalid_count += 1

    total = len(measurements)
    return {
        "accuracy": (exact_matches / total * 100) if total > 0 else 0.0,
        "valid_pct": (valid_count / total * 100) if total > 0 else 0.0,
        "invalid_pct": (invalid_count / total * 100) if total > 0 else 0.0,
        "avg_tanimoto": (tanimoto_sum / tanimoto_count) if tanimoto_count > 0 else 0.0,
        "formula_match_pct": (formula_matches / total * 100) if total > 0 else 0.0,
    }


def run_dual_validation(
    model: "torch.nn.Module",
    parameter_dict: ParameterDict,
    tokenizer: SmilesTokenizer,
    device: "torch.device",
    real_val_measurements: List,
    sim_val_measurements: List,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Validate on both real and simulated validation samples.

    Returns
    -------
    tuple(dict, dict)
        ``(real_metrics, sim_metrics)`` from :func:`compute_greedy_metrics`.
    """
    print(f"  [Validation] Real samples: {len(real_val_measurements)}")
    real_metrics = compute_greedy_metrics(
        model, parameter_dict, tokenizer, real_val_measurements, device
    )
    print(
        f'  [Validation] Real  — Acc: {real_metrics["accuracy"]:.2f}% | '
        f'Formula: {real_metrics["formula_match_pct"]:.2f}% | '
        f'Valid: {real_metrics["valid_pct"]:.1f}% | '
        f'Tanimoto: {real_metrics["avg_tanimoto"]:.3f}'
    )

    print(f"  [Validation] Simulated samples: {len(sim_val_measurements)}")
    sim_metrics = compute_greedy_metrics(
        model, parameter_dict, tokenizer, sim_val_measurements, device
    )
    print(
        f'  [Validation] Sim   — Acc: {sim_metrics["accuracy"]:.2f}% | '
        f'Formula: {sim_metrics["formula_match_pct"]:.2f}% | '
        f'Valid: {sim_metrics["valid_pct"]:.1f}% | '
        f'Tanimoto: {sim_metrics["avg_tanimoto"]:.3f}'
    )

    return real_metrics, sim_metrics
