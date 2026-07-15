#!/usr/bin/env python
"""Thin launcher for the combined (simulated + real) training workflow.

This is a convenience wrapper so the project can be driven from a source
checkout without installing it first. All logic lives in
:func:`gcms_transformer.cli.combined_main`; this module only ensures the
``src`` layout is importable and then delegates.

Once the package is installed (``pip install -e .``) the console-script
``gcms-train-combined`` is equivalent to running this file.

Examples
--------
Prepare and split both datasets once::

    python train_combined.py --config configs/config_combined.json \\
        --prepare-data-only --make-split

Train on combined data with 5x real-only augmentation, then test::

    python train_combined.py --config configs/config_combined.json --train \\
        --precision fp16 --smiles-aug 5 --epochs 50 --patience 20 --eval-test

Beam-search evaluation of an existing model on the test set::

    python train_combined.py --config configs/config_combined.json \\
        --eval-beam --eval-test --beam-width 10 --beam-batch-size 256
"""

from __future__ import annotations

import sys
from pathlib import Path

# Make ``src/`` importable when running from a source checkout (no install).
_SRC = Path(__file__).resolve().parent / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from gcms_transformer.cli import combined_main  # noqa: E402

if __name__ == "__main__":
    combined_main()
