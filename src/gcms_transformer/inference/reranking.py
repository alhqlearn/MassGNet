"""Frequency / formula / molecular-weight reranking of sampled candidates.

The top-k sampler produces many raw SMILES strings per spectrum. This module
turns those raw samples into a ranked list of unique candidate molecules using
three layers:

* **Layer 1 - Frequency**: group raw samples by canonical SMILES and count how
  often each structure was sampled (a truth-free consensus signal).
* **Layer 2 - Formula**: candidates whose molecular formula matches the target
  float to the top.
* **Layer 3 - Molecular weight**: ties are broken by the absolute difference
  between predicted and target exact molecular weight.

Layers 2 and 3 require the ground-truth formula/weight, so they are only used
by the reference-based ordering modes. The ``frequency_only`` mode uses Layer 1
alone and needs no ground truth.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, List, Optional, Tuple

# Sentinel used to describe an unparseable SMILES string.
INVALID_FORMULA = "Invalid"

#: The supported reranking strategies.
RERANK_MODES: Tuple[str, ...] = ("frequency_only", "hierarchical", "freq_first")


@dataclass
class Candidate:
    """A unique candidate molecule aggregated from raw samples.

    Attributes:
        canonical: Canonical (non-isomeric) SMILES, or ``None`` if invalid.
        raw_example: One raw sample string that produced this candidate.
        count: Number of raw samples that mapped to this candidate.
        frequency: ``count`` divided by the total number of raw samples.
        pred_smiles: The SMILES used for reporting (canonical or the raw string).
        pred_formula: Molecular formula, or :data:`INVALID_FORMULA`.
        pred_mw: Exact molecular weight, or ``None`` when invalid.
        pred_mol: The RDKit ``Mol`` object, or ``None`` when invalid.
    """

    canonical: Optional[str]
    raw_example: str
    count: int
    pred_smiles: str
    pred_formula: str
    pred_mw: Optional[float]
    pred_mol: Any = field(default=None, repr=False)
    frequency: float = 0.0

    @property
    def is_valid(self) -> bool:
        """Whether this candidate parsed to a valid molecule."""
        return self.canonical is not None


def annotate(smiles: Optional[str]) -> Tuple[Optional[str], str, Optional[float], Any]:
    """Canonicalize a SMILES string and derive its formula and weight.

    Args:
        smiles: The SMILES string to annotate.

    Returns:
        A tuple ``(canonical, formula, exact_mw, mol)``. On failure this is
        ``(None, "Invalid", None, None)``.
    """
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors

    if not smiles or not isinstance(smiles, str):
        return None, INVALID_FORMULA, None, None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, INVALID_FORMULA, None, None
    canon = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
    formula = rdMolDescriptors.CalcMolFormula(mol)
    mw = round(rdMolDescriptors.CalcExactMolWt(mol), 4)
    return canon, formula, mw, mol


def tanimoto(mol_a: Any, mol_b: Any) -> float:
    """Morgan (radius 2) Tanimoto similarity between two RDKit molecules.

    Args:
        mol_a: First molecule (or ``None``).
        mol_b: Second molecule (or ``None``).

    Returns:
        Similarity in ``[0, 1]``; ``0.0`` if either molecule is ``None`` or on
        any RDKit error.
    """
    if mol_a is None or mol_b is None:
        return 0.0
    try:
        from rdkit.Chem import AllChem, DataStructs

        fp_a = AllChem.GetMorganFingerprintAsBitVect(mol_a, 2)
        fp_b = AllChem.GetMorganFingerprintAsBitVect(mol_b, 2)
        return float(DataStructs.FingerprintSimilarity(fp_a, fp_b))
    except Exception:  # noqa: BLE001 - similarity is best-effort.
        return 0.0


class CandidateReranker:
    """Aggregate raw samples into candidates and order them.

    Args:
        mode: One of :data:`RERANK_MODES`. Governs :meth:`rerank`.
    """

    def __init__(self, mode: str = "hierarchical") -> None:
        if mode not in RERANK_MODES:
            raise ValueError(
                f"Unknown rerank mode {mode!r}; expected one of {RERANK_MODES}."
            )
        self.mode = mode

    @staticmethod
    def build_candidate_groups(raw_samples: List[str]) -> List[Candidate]:
        """Group raw samples by canonical structure and count occurrences.

        Invalid samples are grouped by their raw text so they can still be
        reported (and counted) without polluting the valid candidates.

        Args:
            raw_samples: Raw SMILES strings drawn by the sampler.

        Returns:
            A list of :class:`Candidate` objects (valid first, then invalid).
        """
        if not raw_samples:
            return []

        canon_to_info: "OrderedDict[str, Candidate]" = OrderedDict()
        invalid_to_count: "OrderedDict[str, int]" = OrderedDict()

        for raw in raw_samples:
            if not raw:
                invalid_to_count[""] = invalid_to_count.get("", 0) + 1
                continue
            canon, formula, mw, mol = annotate(raw)
            if canon is None:
                invalid_to_count[raw] = invalid_to_count.get(raw, 0) + 1
            elif canon not in canon_to_info:
                canon_to_info[canon] = Candidate(
                    canonical=canon,
                    raw_example=raw,
                    count=1,
                    pred_smiles=canon,
                    pred_formula=formula,
                    pred_mw=mw,
                    pred_mol=mol,
                )
            else:
                canon_to_info[canon].count += 1

        total = len(raw_samples)
        groups: List[Candidate] = []
        for cand in canon_to_info.values():
            cand.frequency = cand.count / total
            groups.append(cand)
        for raw, cnt in invalid_to_count.items():
            groups.append(
                Candidate(
                    canonical=None,
                    raw_example=raw,
                    count=cnt,
                    pred_smiles=raw,
                    pred_formula=INVALID_FORMULA,
                    pred_mw=None,
                    pred_mol=None,
                    frequency=cnt / total,
                )
            )
        return groups

    def rerank(
        self,
        groups: List[Candidate],
        true_formula: Optional[str],
        true_mw: Optional[float],
    ) -> List[Candidate]:
        """Order candidates according to this reranker's mode.

        Args:
            groups: Candidates from :meth:`build_candidate_groups`.
            true_formula: Ground-truth molecular formula (for Layer 2).
            true_mw: Ground-truth exact molecular weight (for Layer 3).

        Returns:
            A new list of candidates in ranked order.
        """
        if not groups:
            return []

        decorated = []
        for orig_rank, cand in enumerate(groups):
            formula_match = int(
                cand.pred_formula == true_formula
                and cand.pred_formula != INVALID_FORMULA
            )
            if cand.pred_mw is not None and true_mw is not None:
                mw_diff = abs(cand.pred_mw - true_mw)
            else:
                mw_diff = float("inf")
            decorated.append(
                {
                    "orig_rank": orig_rank,
                    "neg_count": -cand.count,
                    "neg_formula_match": -formula_match,
                    "mw_diff": mw_diff,
                    "cand": cand,
                }
            )

        if self.mode == "frequency_only":
            key = lambda d: (d["neg_count"], d["orig_rank"])  # noqa: E731
        elif self.mode == "hierarchical":
            key = lambda d: (  # noqa: E731
                d["neg_formula_match"],
                d["mw_diff"],
                d["neg_count"],
                d["orig_rank"],
            )
        else:  # freq_first
            key = lambda d: (  # noqa: E731
                d["neg_count"],
                d["neg_formula_match"],
                d["mw_diff"],
                d["orig_rank"],
            )

        decorated.sort(key=key)
        return [d["cand"] for d in decorated]

    @staticmethod
    def order_by_first_appearance(
        raw_samples: List[str], groups: List[Candidate]
    ) -> List[Candidate]:
        """Order candidates by when they first appeared in the raw samples.

        This is the "original" (model-order) baseline the rerankers are
        compared against.

        Args:
            raw_samples: The raw sample strings, in sampling order.
            groups: Candidates from :meth:`build_candidate_groups`.

        Returns:
            Candidates ordered by first appearance in ``raw_samples``.
        """
        seen: "OrderedDict[str, bool]" = OrderedDict()
        for raw in raw_samples:
            if not raw:
                key = "__invalid__::"
            else:
                canon, _, _, _ = annotate(raw)
                key = canon if canon is not None else f"__invalid__::{raw}"
            if key not in seen:
                seen[key] = True

        group_by_key = {}
        for cand in groups:
            key = (
                cand.canonical
                if cand.canonical is not None
                else f"__invalid__::{cand.raw_example}"
            )
            group_by_key[key] = cand
        return [group_by_key[k] for k in seen if k in group_by_key]
