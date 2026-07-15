"""Stream chunked datasets in mini-batches with inter-chunk shuffling.

Training benefits from shuffling *across* chunks, not just within them, but the
data is too large to load at once. :class:`BatchGenerator` shuffles the chunk
order and the samples inside each chunk on the fly, yielding batches without
ever holding more than one chunk in memory.
"""

from __future__ import annotations

import gc
import pickle
import random
from pathlib import Path
from typing import Any, Dict, Iterator, List

from .structures import GCMSMeasurement

ParameterDict = Dict[str, Any]


class BatchGenerator:
    """Yield mini-batches of measurements from a chunked dataset split.

    Args:
        parameter_dict: Config providing ``batch_size``.
        dataset: Dataset folder name under ``dataset/``.
        subset: One of ``"train"``, ``"validation"``, ``"test"`` or
            ``"subtrain"`` (a random 10% sample of the training split used for
            quick sanity checks).

    Raises:
        Exception: If the chunked data or an invalid subset is requested.
    """

    def __init__(self, parameter_dict: ParameterDict, dataset: str, subset: str) -> None:
        self.parameter_dict = parameter_dict
        self.dataset = dataset
        self.subset = subset
        self.is_subtrain = False

        if subset in ("train", "validation", "test"):
            data_dir = Path.cwd().joinpath("dataset", dataset, subset)
            self._init_from_dir(data_dir)
        elif subset == "subtrain":
            train_dir = Path.cwd().joinpath("dataset", dataset, "train")
            self._init_from_dir(train_dir)
            # Sub-train uses only ~10% of the training data.
            self.total_measurements = round(self.total_measurements * 0.1)
            self.is_subtrain = True
        else:
            raise Exception(
                "Selected dataset invalid (Valid sets: train, validation, test)"
            )

        self.batch_size: int = parameter_dict["batch_size"]

    def _init_from_dir(self, data_dir: Path) -> None:
        """Load the chunk manifest for ``data_dir`` and record its size."""
        metadata_file = data_dir / "metadata.pickle"
        if not metadata_file.exists():
            raise Exception(
                f"Chunked data not found at {data_dir}. Please run data preparation first."
            )
        self.data_dir = data_dir
        with open(metadata_file, "rb") as handle:
            self.metadata = pickle.load(handle)
        self.total_measurements: int = self.metadata["total_measurements"]
        self.num_chunks: int = self.metadata["num_chunks"]
        print(
            f"[BatchGenerator] Using chunked data: {self.total_measurements} "
            f"measurements in {self.num_chunks} chunks"
        )

    def _load_chunk(self, chunk_idx: int) -> List[GCMSMeasurement]:
        """Load a single chunk from disk."""
        with open(self.data_dir / f"chunk_{chunk_idx:04d}.pickle", "rb") as handle:
            return pickle.load(handle)

    def next_batch(self) -> Iterator[List[GCMSMeasurement]]:
        """Iterate over the split, yielding lists of measurements.

        For the ``train`` subset both the chunk order and the samples within
        each chunk are shuffled. The ``subtrain`` subset pools all chunks,
        shuffles, and takes the first 10%.

        Yields:
            Lists of :class:`GCMSMeasurement` of length ``<= batch_size``.
        """
        if self.is_subtrain:
            measurements_pool: List[GCMSMeasurement] = []
            for chunk_idx in range(self.num_chunks):
                measurements_pool.extend(self._load_chunk(chunk_idx))

            random.shuffle(measurements_pool)
            measurements_pool = measurements_pool[: self.total_measurements]

            for ndx in range(0, len(measurements_pool), self.batch_size):
                yield measurements_pool[ndx : min(ndx + self.batch_size, len(measurements_pool))]
            return

        chunk_indices = list(range(self.num_chunks))
        if self.subset == "train":
            random.shuffle(chunk_indices)

        for chunk_idx in chunk_indices:
            chunk_data = self._load_chunk(chunk_idx)
            if self.subset == "train":
                random.shuffle(chunk_data)

            for ndx in range(0, len(chunk_data), self.batch_size):
                yield chunk_data[ndx : min(ndx + self.batch_size, len(chunk_data))]

            del chunk_data
            gc.collect()

    def get_set_size(self) -> int:
        """Return the number of measurements in this subset."""
        return self.total_measurements
