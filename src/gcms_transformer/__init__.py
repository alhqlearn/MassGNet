"""
gcms_transformer
================

A Transformer-based sequence-to-sequence model that predicts molecular
structures (SMILES) from Gas-Chromatography / Electron-Ionization Mass
Spectrometry (GC-EI-MS) spectra.

The package is organised into focused sub-packages:

* :mod:`gcms_transformer.data`       -- data structures, CSV ingestion,
  chunked splitting, tokenisation, batching and SMILES augmentation.
* :mod:`gcms_transformer.models`     -- the neural network: embeddings,
  the peak-relationship encoder, the transformer and the loss function.
* :mod:`gcms_transformer.inference`  -- greedy, top-k and beam-search decoders,
  plus frequency/formula/MW candidate reranking.
* :mod:`gcms_transformer.evaluation` -- chemistry-aware metrics and evaluators.
* :mod:`gcms_transformer.training`   -- schedulers, early stopping and the two
  training entry points (simulated-only and combined sim+real).
* :mod:`gcms_transformer.utils`      -- performance tuning and memory helpers.

See ``README.md`` for the full workflow and command-line usage.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

__version__ = "1.0.0"

# The heavy scientific dependencies (torch, rdkit, deepchem) are only imported
# when a symbol is actually accessed, via :pep:`562` module ``__getattr__``.
# This keeps ``import gcms_transformer`` cheap (e.g. for reading ``__version__``)
# and avoids hard-failing in environments where those libraries are absent.
_LAZY_EXPORTS = {
    # config
    "load_config": "gcms_transformer.config",
    "CHUNK_SIZE": "gcms_transformer.config",
    "DEFAULT_MAX_MZ": "gcms_transformer.config",
    # data
    "EISpectrum": "gcms_transformer.data",
    "GCMSMeasurement": "gcms_transformer.data",
    "DataProcessor": "gcms_transformer.data",
    "DatasetSplitter": "gcms_transformer.data",
    "SmilesTokenizer": "gcms_transformer.data",
    "BatchGenerator": "gcms_transformer.data",
    "SpectrumUtils": "gcms_transformer.data",
    # models
    "ImprovedTransformer": "gcms_transformer.models",
    # inference
    "greedy_decoding_run": "gcms_transformer.inference",
    "beam_search_decoding_batch": "gcms_transformer.inference",
    "evaluate_beam_search": "gcms_transformer.inference",
    "TopKSampler": "gcms_transformer.inference",
    "CandidateReranker": "gcms_transformer.inference",
    "annotate": "gcms_transformer.inference",
    "tanimoto": "gcms_transformer.inference",
    # evaluation
    "evaluate_model": "gcms_transformer.evaluation",
    "evaluate_combined_model": "gcms_transformer.evaluation",
    "run_topk_rerank_evaluation": "gcms_transformer.evaluation",
    "TopKRerankConfig": "gcms_transformer.evaluation",
    "TopKRerankEvaluator": "gcms_transformer.evaluation",
    # training
    "train_model": "gcms_transformer.training",
    "train_combined": "gcms_transformer.training",
}

__all__ = ["__version__", *sorted(_LAZY_EXPORTS)]

if TYPE_CHECKING:  # pragma: no cover - import hints for type checkers/IDEs
    from .config import CHUNK_SIZE, DEFAULT_MAX_MZ, load_config
    from .data import (
        BatchGenerator,
        DataProcessor,
        DatasetSplitter,
        EISpectrum,
        GCMSMeasurement,
        SmilesTokenizer,
        SpectrumUtils,
    )
    from .evaluation import (
        TopKRerankConfig,
        TopKRerankEvaluator,
        evaluate_combined_model,
        evaluate_model,
        run_topk_rerank_evaluation,
    )
    from .inference import (
        CandidateReranker,
        TopKSampler,
        annotate,
        beam_search_decoding_batch,
        evaluate_beam_search,
        greedy_decoding_run,
        tanimoto,
    )
    from .models import ImprovedTransformer
    from .training import train_combined, train_model


def __getattr__(name: str) -> Any:
    """Lazily import and return a top-level public symbol (:pep:`562`)."""
    module_path = _LAZY_EXPORTS.get(name)
    if module_path is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    module = importlib.import_module(module_path)
    return getattr(module, name)


def __dir__() -> list[str]:
    """Include lazily exported names in ``dir(gcms_transformer)``."""
    return sorted(set(globals()) | set(_LAZY_EXPORTS))
