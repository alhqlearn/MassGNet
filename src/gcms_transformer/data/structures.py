"""Core data structures for spectra and measurements.

These lightweight containers are what get pickled into the on-disk chunks and
passed through the whole pipeline. They are deliberately plain (no heavy logic)
so that pickling stays fast and backwards compatible.
"""

from __future__ import annotations

from typing import List, Optional


class EISpectrum:
    """An Electron-Ionization (EI) mass spectrum.

    The spectrum is stored as a dense, max-normalised intensity vector where
    index ``i`` holds the intensity at ``m/z == i + 1``.

    Attributes:
        intensity_vector: Per-``m/z`` intensities, normalised so the base peak
            equals ``1.0`` and sub-threshold peaks are zeroed out.
    """

    intensity_vector: List[float]

    def __init__(self, intensity_vector: List[float]) -> None:
        self.intensity_vector = intensity_vector


class GCMSMeasurement:
    """A single GC-MS measurement: one spectrum paired with one compound.

    Attributes:
        measurement_name: Human-readable identifier (or an auto-generated
            ``compound_<idx>`` when the source CSV has no ``NAME`` column).
        compound_smiles: Ground-truth SMILES string for the compound.
        spectrum: The associated :class:`EISpectrum`.
        retention_index: GC retention index (unused by the current model;
            reserved for future retention-aware variants).
        predicted_smiles: Model prediction, filled in during inference.
        sampling_result: Optional decoding artefact (e.g. per-token
            probabilities from top-k sampling).
    """

    measurement_name: str
    compound_smiles: str
    spectrum: EISpectrum
    retention_index: float
    predicted_smiles: str

    def __init__(
        self,
        measurment_name: str,
        true_smiles: str,
        spectrum: EISpectrum,
        retention_index: float = 0.0,
    ) -> None:
        # NOTE: the ``measurment_name`` parameter keeps its original
        # (mis-spelled) name for backwards compatibility with existing pickles.
        self.measurement_name = measurment_name
        self.compound_smiles = true_smiles
        self.spectrum = spectrum
        self.retention_index = retention_index
        self.predicted_smiles = ""
        self.sampling_result: Optional[object] = None
