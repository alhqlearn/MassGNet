"""SMILES augmentation via atom-order randomisation.

The same molecule can be written as many different valid SMILES strings. Feeding
the model several random spellings of the *same* structure (paired with the same
spectrum) is a strong regulariser, especially for scarce real-world data. This
module generates those random, non-canonical spellings.
"""

from __future__ import annotations

import random
from typing import List, Optional, Tuple, Union

from rdkit import Chem


def randomize_smiles(smiles: str) -> str:
    """Return a random (non-canonical) SMILES for the same molecule.

    The atom order is shuffled and re-serialised. If parsing fails or the
    molecule has one atom or fewer, the input is returned unchanged.

    Args:
        smiles: A SMILES string.

    Returns:
        A randomised SMILES for the same molecule (or the original on failure).
    """
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return smiles
        n_atoms = mol.GetNumAtoms()
        if n_atoms <= 1:
            return smiles
        atom_order = list(range(n_atoms))
        random.shuffle(atom_order)
        renumbered = Chem.RenumberAtoms(mol, atom_order)
        return Chem.MolToSmiles(renumbered, canonical=False, isomericSmiles=False)
    except Exception:
        return smiles


def augment_smiles_batch(
    smiles_list: List[str],
    n_augmentations: int,
    spectra_list: Optional[list] = None,
) -> Union[List[str], Tuple[List[str], list]]:
    """Expand a batch with randomised SMILES variants.

    Each input molecule contributes its original SMILES plus up to
    ``n_augmentations - 1`` distinct randomised spellings (duplicates are
    avoided where possible). If ``spectra_list`` is supplied, the matching
    spectrum is duplicated alongside each variant so the two lists stay aligned.

    Args:
        smiles_list: The SMILES strings to augment.
        n_augmentations: Target number of copies per molecule (``<= 1`` disables
            augmentation).
        spectra_list: Optional parallel list of spectra to duplicate in lockstep.

    Returns:
        Either the augmented SMILES list, or a ``(smiles, spectra)`` tuple when
        ``spectra_list`` was provided.
    """
    if n_augmentations <= 1:
        if spectra_list is not None:
            return smiles_list, spectra_list
        return smiles_list

    aug_smiles: List[str] = []
    aug_spectra: list = []

    for idx, smi in enumerate(smiles_list):
        aug_smiles.append(smi)
        if spectra_list is not None:
            aug_spectra.append(spectra_list[idx])

        seen = {smi}
        attempts = 0
        max_attempts = n_augmentations * 3
        generated = 0

        # First pass: prefer *distinct* variants.
        while generated < (n_augmentations - 1) and attempts < max_attempts:
            rand_smi = randomize_smiles(smi)
            attempts += 1
            if rand_smi not in seen:
                seen.add(rand_smi)
                aug_smiles.append(rand_smi)
                if spectra_list is not None:
                    aug_spectra.append(spectra_list[idx])
                generated += 1

        # Second pass: if the molecule has few distinct spellings, allow repeats
        # so every molecule reaches the requested multiplicity.
        while generated < (n_augmentations - 1):
            rand_smi = randomize_smiles(smi)
            aug_smiles.append(rand_smi)
            if spectra_list is not None:
                aug_spectra.append(spectra_list[idx])
            generated += 1

    if spectra_list is not None:
        return aug_smiles, aug_spectra
    return aug_smiles
