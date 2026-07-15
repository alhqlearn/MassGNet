#!/usr/bin/env python
"""Thin launcher for the simulated-only baseline workflow.

This reproduces the original single-dataset training path (prepare/split the
simulated dataset, then train, greedy-evaluate, or beam-evaluate). The primary
experiments use the combined workflow in :mod:`train_combined`; use this
launcher to reproduce the simulated-only baseline.

All logic lives in :func:`gcms_transformer.cli.simulated_main`; this module
only ensures the ``src`` layout is importable and then delegates. Once the
package is installed (``pip install -e .``) the console-script ``gcms-run`` is
equivalent to running this file.

Examples
--------
Prepare data and create a fresh split::

    python run.py --config config.hjson --prepare-data-only --make-split

Train, then evaluate on validation and test::

    python run.py --config config.hjson --train --eval-val --eval-test

Beam-search evaluation on the test set::

    python run.py --config config.hjson --eval-beam --beam-subset test \\
        --beam-width 10
"""

from __future__ import annotations

import sys
from pathlib import Path

# Make ``src/`` importable when running from a source checkout (no install).
_SRC = Path(__file__).resolve().parent / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from gcms_transformer.cli import simulated_main  # noqa: E402

if __name__ == "__main__":
    simulated_main()
