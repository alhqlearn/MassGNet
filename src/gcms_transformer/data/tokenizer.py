"""SMILES tokenisation built on DeepChem's BERT-style ``SmilesTokenizer``.

The vocabulary (``data/vocab.txt``) is a WordPiece-style vocab of SMILES atoms
and bond symbols with the usual special tokens (``[PAD]``, ``[CLS]``, ``[SEP]``,
``[MASK]``, ``[UNK]``). ``[CLS]`` acts as the decoder start token and ``[SEP]``
as the end token.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import torch
from deepchem.feat.smiles_tokenizer import SmilesTokenizer as DeepChemTokenizer

ParameterDict = Dict[str, Any]


class SmilesTokenizer:
    """Encode/decode SMILES strings to and from token-index sequences.

    Args:
        parameter_dict: Config dict. ``tgt_max_length`` controls right-padding;
            the optional ``vocab_path`` key overrides the default vocabulary
            location (``<cwd>/dataset/vocab.txt``).
    """

    def __init__(self, parameter_dict: ParameterDict) -> None:
        self.tgt_max_length: int = parameter_dict["tgt_max_length"]
        vocab_path = parameter_dict.get(
            "vocab_path", Path.cwd().joinpath("dataset", "vocab.txt")
        )
        self.tokenizer = DeepChemTokenizer(str(vocab_path))

    def tokenize_smile(self, smiles: str) -> List[int]:
        """Tokenise a SMILES string and right-pad to ``tgt_max_length``.

        Args:
            smiles: The SMILES string to encode.

        Returns:
            A list of token indices of length ``tgt_max_length``, padded with
            ``0`` (``[PAD]``).
        """
        tokenized = self.tokenizer.encode(smiles)
        tokenized.extend([0] * (self.tgt_max_length - len(tokenized)))
        return tokenized

    def detokenize(self, tokenized: "torch.LongTensor") -> str:
        """Convert a tensor of token indices back into a SMILES string.

        Args:
            tokenized: A 1-D tensor / sequence of token indices.

        Returns:
            The decoded string, still containing special tokens and spaces;
            callers typically strip ``[CLS]``/``[SEP]``/``[PAD]`` and whitespace.
        """
        return self.tokenizer.decode(tokenized)
