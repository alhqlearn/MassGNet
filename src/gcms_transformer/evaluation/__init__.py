"""Evaluation subpackage: SMILES metrics and full model evaluators.

Public API
----------
Metric helpers (:mod:`gcms_transformer.evaluation.metrics`):
    ``canonicalize_smiles``, ``compute_accuracy_from_predictions``,
    ``compute_validation_metrics``, ``compute_greedy_metrics``,
    ``run_dual_validation``.

Evaluators (:mod:`gcms_transformer.evaluation.evaluator`):
    ``evaluate_model`` (simulated-only workflow) and
    ``evaluate_combined_model`` (combined sim + real workflow).
"""

from .evaluator import evaluate_combined_model, evaluate_model
from .topk_rerank import (
    TopKRerankConfig,
    TopKRerankEvaluator,
    load_inference_csv,
    run_topk_rerank_evaluation,
)
from .metrics import (
    canonicalize_smiles,
    clean_detokenized_smiles,
    compute_accuracy_from_predictions,
    compute_greedy_metrics,
    compute_validation_metrics,
    run_dual_validation,
)

__all__ = [
    "canonicalize_smiles",
    "clean_detokenized_smiles",
    "compute_accuracy_from_predictions",
    "compute_validation_metrics",
    "compute_greedy_metrics",
    "run_dual_validation",
    "evaluate_model",
    "evaluate_combined_model",
    "TopKRerankConfig",
    "TopKRerankEvaluator",
    "run_topk_rerank_evaluation",
    "load_inference_csv",
]
