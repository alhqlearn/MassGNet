#!/usr/bin/env python
"""Thin launcher for the top-k sampling + reranking workflow.

Draws many top-k stochastic samples per spectrum in a single decoder pass, then
reranks the unique candidates by sampling frequency, molecular-formula match,
and molecular-weight proximity. Reports cumulative top-k accuracy and the
cumulative mean best Tanimoto in top-k for the original, frequency-only, and
selected rerank orderings.

All logic lives in :func:`gcms_transformer.cli.topk_rerank_main`; this module
only ensures the ``src`` layout is importable and then delegates. Once the
package is installed (``pip install -e .``) the console-script
``gcms-predict-topk`` is equivalent to running this file.

Examples
--------
Sample 100 candidates each, evaluate top-10 with hierarchical reranking::

    python predict_topk_rerank.py --config configs/config_combined.json \\
        --input test.csv --output topk_out \\
        --num-samples 100 --top-k 10 --sampling-top-k 10 --temperature 1.0

Frequency-only consensus (no ground truth used for ordering)::

    python predict_topk_rerank.py --config configs/config_combined.json \\
        --input test.csv --rerank-mode frequency_only --num-samples 50
"""

from __future__ import annotations

import sys
from pathlib import Path

# Make ``src/`` importable when running from a source checkout (no install).
_SRC = Path(__file__).resolve().parent / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from gcms_transformer.cli import topk_rerank_main  # noqa: E402

if __name__ == "__main__":
    topk_rerank_main()
