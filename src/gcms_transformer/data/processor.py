"""Ingest raw CSV spectra into memory-safe, pickled measurement chunks.

The source CSVs can contain millions of rows, so nothing is ever held in RAM in
full. :class:`DataProcessor` streams the CSV, parses each spectrum into a dense
normalised vector, and writes fixed-size pickle chunks plus a ``metadata.pickle``
manifest.
"""

from __future__ import annotations

import ast
import gc
import pickle
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

try:  # Progress bar is optional.
    from tqdm import tqdm
except ImportError:  # pragma: no cover - falls back to a no-op iterator.
    def tqdm(iterable, **_kwargs):  # type: ignore[no-redef]
        return iterable

from ..config import CHUNK_SIZE, DEFAULT_MAX_MZ
from .structures import EISpectrum, GCMSMeasurement

#: Peaks below this (max-normalised) intensity are treated as noise and zeroed.
PEAK_THRESHOLD: float = 0.005


class DataProcessor:
    """Parse CSV spectra into training-ready :class:`GCMSMeasurement` chunks.

    Args:
        max_mz: Highest ``m/z`` retained when vectorising a spectrum.
        chunk_size: Number of measurements stored per pickle chunk.
    """

    def __init__(self, max_mz: int = DEFAULT_MAX_MZ, chunk_size: int = CHUNK_SIZE) -> None:
        self.max_mz = max_mz
        self.chunk_size = chunk_size

    def parse_spectrum_string(self, spectrum_str: str) -> List[float]:
        """Parse a ``{m/z: intensity, ...}`` string into a normalised vector.

        The vector is max-normalised (base peak -> ``1.0``), rounded to 5
        decimals, and thresholded so peaks below :data:`PEAK_THRESHOLD` become
        exactly zero.

        Args:
            spectrum_str: A Python-dict-literal string, e.g. ``"{41: 999, 43: 500}"``.

        Returns:
            A dense intensity vector of length ``max_mz``.

        Raises:
            ValueError: If the string cannot be parsed into a dict.
        """
        try:
            spectrum_dict = ast.literal_eval(spectrum_str)
        except Exception as exc:  # noqa: BLE001 - re-raised as ValueError below.
            raise ValueError(f"Failed to parse spectrum string: {spectrum_str}") from exc

        intensity_vector = np.zeros(self.max_mz)
        for mz, intensity in spectrum_dict.items():
            mz_int = int(mz)
            if 0 < mz_int <= self.max_mz:
                intensity_vector[mz_int - 1] = float(intensity)

        max_intensity = np.max(intensity_vector)
        if max_intensity > 0:
            intensity_vector = intensity_vector / max_intensity

        intensity_vector = np.around(intensity_vector, 5)
        intensity_vector[intensity_vector < PEAK_THRESHOLD] = 0

        return intensity_vector.tolist()

    def load_and_save_csv_chunked(self, csv_path: str, output_dir: Path) -> int:
        """Stream a CSV into pickled chunks and write a metadata manifest.

        The CSV must contain ``SMILES`` and ``SPECTRUM`` columns; a ``NAME``
        column is used if present, otherwise names are auto-generated as
        ``compound_<idx>``.

        Args:
            csv_path: Path to the source CSV.
            output_dir: Directory for the ``chunk_XXXX.pickle`` files and
                ``metadata.pickle``.

        Returns:
            The total number of measurements successfully processed.

        Raises:
            ValueError: If the required columns are missing.
        """
        print(f"[DataProcessor] Loading and chunking data from {csv_path}...")
        output_dir.mkdir(parents=True, exist_ok=True)

        df = pd.read_csv(csv_path)
        total_rows = len(df)
        print(f"[DataProcessor] Total measurements to process: {total_rows}")

        if "SMILES" not in df.columns or "SPECTRUM" not in df.columns:
            raise ValueError("CSV must contain 'SMILES' and 'SPECTRUM' columns")

        chunk_idx = 0
        current_chunk: List[GCMSMeasurement] = []
        total_processed = 0

        for idx, row in tqdm(df.iterrows(), total=total_rows, desc="Processing and chunking"):
            smiles = str(row["SMILES"])
            spectrum_str = str(row["SPECTRUM"])

            try:
                intensity_vector = self.parse_spectrum_string(spectrum_str)
            except Exception as exc:  # noqa: BLE001 - a bad row must not abort the run.
                print(f"[DataProcessor] Warning: Failed to parse spectrum at row {idx}: {exc}")
                continue

            spectrum = EISpectrum(intensity_vector)
            name = str(row["NAME"]) if "NAME" in df.columns else f"compound_{idx}"

            measurement = GCMSMeasurement(
                measurment_name=name,
                true_smiles=smiles,
                spectrum=spectrum,
                retention_index=0.0,
            )
            current_chunk.append(measurement)
            total_processed += 1

            if len(current_chunk) >= self.chunk_size:
                self._write_chunk(current_chunk, output_dir, chunk_idx)
                current_chunk = []
                chunk_idx += 1
                gc.collect()

        if current_chunk:
            self._write_chunk(current_chunk, output_dir, chunk_idx, final=True)
            chunk_idx += 1

        metadata = {
            "total_measurements": total_processed,
            "num_chunks": chunk_idx,
            "chunk_size": self.chunk_size,
        }
        with open(output_dir / "metadata.pickle", "wb") as handle:
            pickle.dump(metadata, handle)

        print(
            f"[DataProcessor] Created {chunk_idx} chunks with total "
            f"{total_processed} measurements"
        )
        return total_processed

    @staticmethod
    def _write_chunk(
        chunk: List[GCMSMeasurement], output_dir: Path, chunk_idx: int, final: bool = False
    ) -> None:
        """Pickle one chunk to ``chunk_<idx>.pickle`` with a progress message."""
        chunk_file = output_dir / f"chunk_{chunk_idx:04d}.pickle"
        with open(chunk_file, "wb") as handle:
            pickle.dump(chunk, handle, pickle.HIGHEST_PROTOCOL)
        label = "final chunk" if final else "chunk"
        print(f"[DataProcessor] Saved {label} {chunk_idx} with {len(chunk)} measurements")
