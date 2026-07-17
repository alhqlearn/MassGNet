"""Create memory-safe train/validation/test splits from pickled chunks.

The splitter never loads a whole dataset into memory. It shuffles *indices*
(cheap) rather than data, then streams the chunks a second time to route each
measurement to its split. It also detects and repairs SMILES-level leakage
between the training set and the evaluation sets, and can export the final,
clean splits back to CSV.
"""

from __future__ import annotations

import gc
import math
import pickle
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import pandas as pd

try:  # Progress bar is optional.
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable, **_kwargs):  # type: ignore[no-redef]
        return iterable

from ..config import CHUNK_SIZE
from .structures import GCMSMeasurement

ParameterDict = Dict[str, Any]


class DatasetSplitter:
    """Split a chunked dataset into train/validation/test sets on disk.

    Args:
        parameter_dict: Must contain ``split_dataset`` (dataset folder name),
            ``train_validate_test_split`` (three fractions summing to 1) and
            ``split_shuffle_seed`` (RNG seed for reproducibility).
        chunk_size: Number of measurements per output chunk.
    """

    def __init__(self, parameter_dict: ParameterDict, chunk_size: int = CHUNK_SIZE) -> None:
        self.parameter_dict = parameter_dict
        self.dataset: str = parameter_dict["split_dataset"]
        self.split: List[float] = parameter_dict["train_validate_test_split"]
        self.chunk_size = chunk_size

    # ------------------------------------------------------------------ #
    # Splitting
    # ------------------------------------------------------------------ #
    def make_new_split(self) -> None:
        """Create a fresh train/validation/test split via index shuffling.

        No full dataset is ever materialised: indices are shuffled, then chunks
        are streamed once to route each measurement into its target split.
        """
        print("[Splitting] Creating new test/validate/train split from chunks...")

        complete_dir = Path.cwd().joinpath("dataset", self.dataset, "complete")
        with open(complete_dir / "metadata.pickle", "rb") as handle:
            metadata = pickle.load(handle)

        total_measurements: int = metadata["total_measurements"]
        num_chunks: int = metadata["num_chunks"]
        print(f"[Splitting] Total measurements: {total_measurements}")
        print(f"[Splitting] Number of chunks: {num_chunks}")

        n_train = int(round(total_measurements * self.split[0]))
        n_validate = int(math.ceil(total_measurements * self.split[1]))
        n_test = int(math.floor(total_measurements * self.split[2]))
        print(f"[Splitting] Target split - Train: {n_train}, Val: {n_validate}, Test: {n_test}")

        # Shuffle indices (cheap) instead of loading all data.
        print("[Splitting] Creating shuffled indices (memory efficient)...")
        indices = list(range(total_measurements))
        random.seed(self.parameter_dict["split_shuffle_seed"])
        random.shuffle(indices)

        train_indices: Set[int] = set(indices[:n_train])
        val_indices: Set[int] = set(indices[n_train : (n_train + n_validate)])
        test_indices: Set[int] = set(indices[(n_train + n_validate) :])

        print("[Splitting] Indices shuffled. Now splitting data chunk-by-chunk...")

        train_dir = Path.cwd().joinpath("dataset", self.dataset, "train")
        val_dir = Path.cwd().joinpath("dataset", self.dataset, "validation")
        test_dir = Path.cwd().joinpath("dataset", self.dataset, "test")
        for dir_path in (train_dir, val_dir, test_dir):
            dir_path.mkdir(parents=True, exist_ok=True)

        train_measurements: List[GCMSMeasurement] = []
        val_measurements: List[GCMSMeasurement] = []
        test_measurements: List[GCMSMeasurement] = []

        current_idx = 0
        for chunk_idx in tqdm(range(num_chunks), desc="Processing chunks"):
            with open(complete_dir / f"chunk_{chunk_idx:04d}.pickle", "rb") as handle:
                chunk_data = pickle.load(handle)
            for measurement in chunk_data:
                if current_idx in train_indices:
                    train_measurements.append(measurement)
                elif current_idx in val_indices:
                    val_measurements.append(measurement)
                elif current_idx in test_indices:
                    test_measurements.append(measurement)
                current_idx += 1
            del chunk_data
            gc.collect()

        print("[Splitting] All chunks processed. Saving split datasets...")
        self._save_split_chunked(train_measurements, train_dir, "train")
        del train_measurements
        gc.collect()
        self._save_split_chunked(val_measurements, val_dir, "validation")
        del val_measurements
        gc.collect()
        self._save_split_chunked(test_measurements, test_dir, "test")
        del test_measurements
        gc.collect()

        print("[Splitting] Split creation completed!")

    def _save_split_chunked(
        self, measurements: List[GCMSMeasurement], output_dir: Path, split_name: str
    ) -> None:
        """Pickle a list of measurements into chunks plus a metadata manifest."""
        num_chunks = math.ceil(len(measurements) / self.chunk_size) if measurements else 0

        for chunk_idx in range(num_chunks):
            start_idx = chunk_idx * self.chunk_size
            end_idx = min((chunk_idx + 1) * self.chunk_size, len(measurements))
            chunk_data = measurements[start_idx:end_idx]
            with open(output_dir / f"chunk_{chunk_idx:04d}.pickle", "wb") as handle:
                pickle.dump(chunk_data, handle, pickle.HIGHEST_PROTOCOL)

        metadata = {
            "total_measurements": len(measurements),
            "num_chunks": num_chunks,
            "chunk_size": self.chunk_size,
        }
        with open(output_dir / "metadata.pickle", "wb") as handle:
            pickle.dump(metadata, handle)

        print(
            f"[Splitting] Saved {split_name} set: {len(measurements)} "
            f"measurements in {num_chunks} chunks"
        )

    # ------------------------------------------------------------------ #
    # Leakage correction
    # ------------------------------------------------------------------ #
    def check_and_correct_data_leakages(self) -> None:
        """Move any val/test measurement whose SMILES appears in train into train.

        Ensures the training set is a strict superset of overlapping molecules
        and the evaluation sets stay leak-free.
        """
        print("[Splitting] Checking for data leakages...")

        train_dir = Path.cwd().joinpath("dataset", self.dataset, "train")
        with open(train_dir / "metadata.pickle", "rb") as handle:
            train_metadata = pickle.load(handle)

        train_smiles: Set[str] = set()
        for chunk_idx in tqdm(range(train_metadata["num_chunks"]), desc="Loading train SMILES"):
            with open(train_dir / f"chunk_{chunk_idx:04d}.pickle", "rb") as handle:
                chunk_data = pickle.load(handle)
                train_smiles.update(m.compound_smiles for m in chunk_data)
            del chunk_data
            gc.collect()

        print(f"[Splitting] Loaded {len(train_smiles)} unique train SMILES")

        self._check_and_fix_leakage("validation", train_smiles, train_dir)
        self._check_and_fix_leakage("test", train_smiles, train_dir)

        del train_smiles
        gc.collect()
        print("[Splitting] Leakage check completed!")

    def _check_and_fix_leakage(
        self, split_name: str, train_smiles: Set[str], train_dir: Path
    ) -> None:
        """Relocate leaked measurements from one split into the training set."""
        print(f"[Splitting] Checking {split_name} set for leakages...")

        split_dir = Path.cwd().joinpath("dataset", self.dataset, split_name)
        with open(split_dir / "metadata.pickle", "rb") as handle:
            metadata = pickle.load(handle)

        clean_measurements: List[GCMSMeasurement] = []
        leaked_measurements: List[GCMSMeasurement] = []

        for chunk_idx in tqdm(range(metadata["num_chunks"]), desc=f"Checking {split_name}"):
            with open(split_dir / f"chunk_{chunk_idx:04d}.pickle", "rb") as handle:
                chunk_data = pickle.load(handle)
            for measurement in chunk_data:
                if measurement.compound_smiles in train_smiles:
                    leaked_measurements.append(measurement)
                else:
                    clean_measurements.append(measurement)
            del chunk_data
            gc.collect()

        print(f"[Splitting] Found {len(leaked_measurements)} leakages in {split_name} set")

        if leaked_measurements:
            self._save_split_chunked(clean_measurements, split_dir, split_name)

            with open(train_dir / "metadata.pickle", "rb") as handle:
                train_metadata = pickle.load(handle)

            all_train: List[GCMSMeasurement] = []
            for i in range(train_metadata["num_chunks"]):
                with open(train_dir / f"chunk_{i:04d}.pickle", "rb") as handle:
                    all_train.extend(pickle.load(handle))

            all_train.extend(leaked_measurements)
            self._save_split_chunked(all_train, train_dir, "train")
            del all_train
            gc.collect()
        else:
            print(f"[Splitting] No leakages found in {split_name} set")

        del clean_measurements, leaked_measurements
        gc.collect()

    def final_dataset_check(self) -> bool:
        """Return ``True`` iff no train/val or train/test SMILES overlap remains."""
        print("[Splitting] Final check for data leakages...")

        train_smiles = self._load_all_smiles("train")
        val_smiles = self._load_all_smiles("validation")
        test_smiles = self._load_all_smiles("test")

        val_leakages = len(val_smiles & train_smiles)
        test_leakages = len(test_smiles & train_smiles)

        del train_smiles, val_smiles, test_smiles
        gc.collect()

        if (val_leakages + test_leakages) > 0:
            print(f"[Splitting] Data leakages found ({val_leakages + test_leakages} in total)")
            return False
        print("[Splitting] Dataset has no leakages!")
        return True

    def _load_all_smiles(self, split_name: str) -> Set[str]:
        """Load the set of unique SMILES from one split."""
        split_dir = Path.cwd().joinpath("dataset", self.dataset, split_name)
        with open(split_dir / "metadata.pickle", "rb") as handle:
            metadata = pickle.load(handle)

        all_smiles: Set[str] = set()
        for chunk_idx in range(metadata["num_chunks"]):
            with open(split_dir / f"chunk_{chunk_idx:04d}.pickle", "rb") as handle:
                chunk_data = pickle.load(handle)
                all_smiles.update(m.compound_smiles for m in chunk_data)
            del chunk_data
            gc.collect()
        return all_smiles

    # ------------------------------------------------------------------ #
    # CSV export
    # ------------------------------------------------------------------ #
    def export_splits_to_csv(
        self, original_csv_path: str, output_dir: Optional[Path] = None
    ) -> None:
        """Export the final, clean splits back to CSV in the original format.

        Called *after* deduplication and leakage correction so the CSVs reflect
        the final splits. Rows are matched back to the original CSV by ``NAME``
        (or the auto-generated ``compound_<idx>`` when the CSV had no ``NAME``).

        Args:
            original_csv_path: The source CSV that was chunked.
            output_dir: Destination directory (defaults to
                ``dataset/<name>/csv_splits``).
        """
        print(f"[Splitting] Exporting final splits to CSV for {self.dataset}...")

        original_csv = Path(original_csv_path)
        if not original_csv.exists():
            print(f"[Splitting] Original CSV not found: {original_csv}. Skipping CSV export.")
            return

        if output_dir is None:
            output_dir = Path.cwd().joinpath("dataset", self.dataset, "csv_splits")
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        print(f"[Splitting] Loading original CSV: {original_csv}")
        df = pd.read_csv(original_csv)
        has_name = "NAME" in df.columns

        # Map name -> list of row indices (names can collide, so keep a list and
        # pop indices in order to preserve a consistent mapping across splits).
        name_to_indices: Dict[str, List[int]] = {}
        if has_name:
            for idx, val in enumerate(df["NAME"].astype(str).tolist()):
                name_to_indices.setdefault(val, []).append(idx)
        else:
            for idx in range(len(df)):
                name_to_indices[f"compound_{idx}"] = [idx]

        for split_name, out_name in (
            ("train", "train.csv"),
            ("validation", "val.csv"),
            ("test", "test.csv"),
        ):
            split_dir = Path.cwd().joinpath("dataset", self.dataset, split_name)
            meta_file = split_dir / "metadata.pickle"
            if not meta_file.exists():
                print(f"[Splitting] No metadata for {split_name}, skipping CSV export.")
                continue

            with open(meta_file, "rb") as handle:
                metadata = pickle.load(handle)

            row_indices: List[int] = []
            missing = 0
            for chunk_idx in tqdm(
                range(metadata["num_chunks"]), desc=f"Collecting rows for {split_name}"
            ):
                with open(split_dir / f"chunk_{chunk_idx:04d}.pickle", "rb") as handle:
                    chunk_data = pickle.load(handle)
                for measurement in chunk_data:
                    pool = name_to_indices.get(measurement.measurement_name)
                    if pool:
                        row_indices.append(pool.pop(0))
                        if not pool:
                            del name_to_indices[measurement.measurement_name]
                    else:
                        missing += 1
                del chunk_data
                gc.collect()

            if missing:
                print(
                    f"[Splitting] Warning: {missing} measurements in {split_name} "
                    f"could not be matched back to the original CSV by NAME."
                )

            row_indices.sort()  # Stable order for reproducibility.
            split_df = df.iloc[row_indices].reset_index(drop=True)
            out_path = output_dir / out_name
            split_df.to_csv(out_path, index=False)
            print(f"[Splitting] Wrote {split_name} CSV: {out_path} ({len(split_df)} rows)")

        print(f"[Splitting] CSV export completed. Files saved in: {output_dir}")
