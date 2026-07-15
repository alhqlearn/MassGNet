"""Project-wide constants and configuration helpers.

The training/evaluation hyper-parameters live in a JSON file (see
``configs/config_combined.json``) and are passed around the code base as a
plain ``dict`` (referred to as ``parameter_dict`` throughout). This module
centralises the few genuinely global constants and provides small, typed
helpers for loading that JSON.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Union

#: Number of measurements stored per on-disk pickle chunk. Datasets are never
#: loaded into memory in full; they are streamed chunk-by-chunk. 50k rows keeps
#: each chunk to a manageable size while limiting the number of files.
CHUNK_SIZE: int = 50_000

#: Default maximum ``m/z`` value considered when vectorising a spectrum.
DEFAULT_MAX_MZ: int = 1000

ParameterDict = Dict[str, Any]


def load_config(config_path: Union[str, Path]) -> ParameterDict:
    """Load a JSON configuration file into a ``parameter_dict``.

    Keys beginning with ``_comment`` are documentation-only and are kept as-is;
    the rest of the code simply ignores them.

    Args:
        config_path: Path to the ``.json`` configuration file.

    Returns:
        The parsed configuration as a dictionary.

    Raises:
        FileNotFoundError: If ``config_path`` does not exist.
        json.JSONDecodeError: If the file is not valid JSON.
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(config_path, "r", encoding="utf-8") as handle:
        return json.load(handle)
