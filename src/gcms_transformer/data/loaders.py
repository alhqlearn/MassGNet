"""Split loaders and the cross-dataset leakage guard for combined training.

The combined (simulated + real) workflow needs finer control than
:class:`~gcms_transformer.data.batching.BatchGenerator` provides: it loads
measurements as plain lists (so they can be capped, filtered and reshuffled in
memory), and it enforces that no real evaluation molecule leaks into *either*
training pool.
"""

from __future__ import annotations

import gc
import pickle
import random
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from rdkit import Chem

from .structures import GCMSMeasurement


def load_all_smiles_from_split(dataset_name: str, split: str) -> Set[str]:
    """Load the set of unique SMILES from one chunked split.

    Args:
        dataset_name: Dataset folder name under ``dataset/``.
        split: ``"train"``, ``"validation"`` or ``"test"``.

    Returns:
        The set of unique compound SMILES (empty if the split is missing).
    """
    split_dir = Path.cwd() / "dataset" / dataset_name / split
    meta_file = split_dir / "metadata.pickle"
    if not meta_file.exists():
        return set()

    with open(meta_file, "rb") as handle:
        metadata = pickle.load(handle)

    all_smiles: Set[str] = set()
    for chunk_idx in range(metadata["num_chunks"]):
        with open(split_dir / f"chunk_{chunk_idx:04d}.pickle", "rb") as handle:
            chunk_data = pickle.load(handle)
            all_smiles.update(m.compound_smiles for m in chunk_data)
        del chunk_data
        gc.collect()
    return all_smiles


def load_measurements_from_split(
    dataset_name: str,
    split: str,
    max_samples: Optional[int] = None,
    excluded_smiles: Optional[Set[str]] = None,
) -> List[GCMSMeasurement]:
    """Load measurements from a split, optionally filtering and capping.

    Args:
        dataset_name: Dataset folder name under ``dataset/``.
        split: ``"train"``, ``"validation"`` or ``"test"``.
        max_samples: If set, randomly sub-sample down to this many measurements.
        excluded_smiles: If set, drop any measurement whose SMILES is in this set
            (used to keep simulated data from overlapping real evaluation data).

    Returns:
        A list of :class:`GCMSMeasurement` objects.
    """
    split_dir = Path.cwd() / "dataset" / dataset_name / split
    meta_file = split_dir / "metadata.pickle"
    if not meta_file.exists():
        return []

    with open(meta_file, "rb") as handle:
        metadata = pickle.load(handle)

    all_meas: List[GCMSMeasurement] = []
    for chunk_idx in range(metadata["num_chunks"]):
        with open(split_dir / f"chunk_{chunk_idx:04d}.pickle", "rb") as handle:
            chunk_data = pickle.load(handle)

        if excluded_smiles:
            all_meas.extend(m for m in chunk_data if m.compound_smiles not in excluded_smiles)
        else:
            all_meas.extend(chunk_data)

        del chunk_data
        gc.collect()

        # Early exit once we have comfortably more than needed.
        if max_samples and len(all_meas) >= max_samples * 2:
            break

    if max_samples and len(all_meas) > max_samples:
        random.shuffle(all_meas)
        all_meas = all_meas[:max_samples]

    return all_meas


def _canonical_smiles_or_raw(smiles: str) -> str:
    """Return the stereo-free canonical SMILES, or the raw string on failure."""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is not None:
            return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
    except Exception:
        pass
    return smiles


def move_real_eval_leaks_into_real_train(
    sim_train_measurements: List[GCMSMeasurement],
    real_train_measurements: List[GCMSMeasurement],
    real_val_measurements: List[GCMSMeasurement],
    real_test_measurements: List[GCMSMeasurement],
) -> Tuple[
    List[GCMSMeasurement], List[GCMSMeasurement], List[GCMSMeasurement], Dict[str, int]
]:
    """Guarantee every real val/test molecule is unique to the evaluation set.

    The model trains on both simulated and real data, so a real validation or
    test molecule that also appears in *either* training pool is leakage. Rather
    than dropping such molecules, this guard **moves** them into the real
    training set -- the data is still used for learning while the real val/test
    sets stay strictly leak-free.

    Because only molecules already present in the training pool are moved,
    relocating them adds no new canonical SMILES, so validation and test can be
    cleaned independently without re-contaminating one another. Matching is on
    canonical SMILES, so different spellings of the same molecule are caught.

    Args:
        sim_train_measurements: Simulated training measurements.
        real_train_measurements: Real training measurements (mutated in place).
        real_val_measurements: Real validation measurements to clean.
        real_test_measurements: Real test measurements to clean.

    Returns:
        ``(real_train, clean_real_val, clean_real_test, report)`` where
        ``report`` counts how many molecules were moved and the resulting sizes.
    """
    # Training pool = simulated-train  ∪  real-train (canonical SMILES).
    train_canon: Set[str] = set()
    for m in sim_train_measurements:
        train_canon.add(_canonical_smiles_or_raw(m.compound_smiles))
    for m in real_train_measurements:
        train_canon.add(_canonical_smiles_or_raw(m.compound_smiles))

    moved_val = 0
    clean_val: List[GCMSMeasurement] = []
    for m in real_val_measurements:
        if _canonical_smiles_or_raw(m.compound_smiles) in train_canon:
            real_train_measurements.append(m)
            moved_val += 1
        else:
            clean_val.append(m)

    moved_test = 0
    clean_test: List[GCMSMeasurement] = []
    for m in real_test_measurements:
        if _canonical_smiles_or_raw(m.compound_smiles) in train_canon:
            real_train_measurements.append(m)
            moved_test += 1
        else:
            clean_test.append(m)

    report = {
        "moved_val": moved_val,
        "moved_test": moved_test,
        "real_train_after": len(real_train_measurements),
        "real_val_after": len(clean_val),
        "real_test_after": len(clean_test),
    }
    return real_train_measurements, clean_val, clean_test, report
