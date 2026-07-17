"""Console entry points for both workflows.

This module holds the canonical command-line implementations so they work both
as installed console scripts (``gcms-train-combined`` / ``gcms-run``, declared
in ``pyproject.toml``) and via the thin top-level ``train_combined.py`` /
``run.py`` shims in the repository root.

* :func:`combined_main` -- the primary simulated + real workflow.
* :func:`simulated_main` -- the simulated-only baseline workflow.
"""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path
from typing import Optional

from .config import CHUNK_SIZE

try:  # MLflow is optional across the whole package.
    import mlflow

    _HAS_MLFLOW = True
except ImportError:  # pragma: no cover - depends on environment
    mlflow = None  # type: ignore[assignment]
    _HAS_MLFLOW = False


# ======================================================================
# Combined (simulated + real) workflow
# ======================================================================

def _build_combined_parser() -> argparse.ArgumentParser:
    """Construct the argument parser for the combined workflow."""
    parser = argparse.ArgumentParser(
        description="Train GC-MS Transformer from scratch: simulated + real "
        "combined, SMILES augmentation on real data ONLY"
    )

    parser.add_argument("--config", "-c", required=True, help="Path to config JSON file")
    parser.add_argument("--train", action="store_true", help="Run training from scratch")
    parser.add_argument(
        "--eval-val", action="store_true", help="Evaluate on validation sets (real + sim)"
    )
    parser.add_argument(
        "--eval-test", action="store_true", help="Evaluate on test sets (real + sim)"
    )

    parser.add_argument("--sim-train-samples", type=int, default=None)
    parser.add_argument("--real-train-samples", type=int, default=None)
    parser.add_argument("--sim-val-samples", type=int, default=None)
    parser.add_argument("--sim-test-samples", type=int, default=None)
    parser.add_argument("--real-val-samples", type=int, default=None)
    parser.add_argument("--real-test-samples", type=int, default=None)

    parser.add_argument(
        "--precision", type=str, default=None, choices=["fp32", "fp16", "bf16", "auto"]
    )
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--warmup-epochs", type=int, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--grad-clip", type=float, default=None)
    parser.add_argument("--label-smoothing", type=float, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--val-interval", type=int, default=None)
    parser.add_argument("--smiles-aug", type=int, default=None)

    parser.add_argument("--eval-beam", action="store_true")
    parser.add_argument("--beam-width", type=int, default=50)
    parser.add_argument(
        "--beam-subset", type=str, default="test", choices=["test", "validation"]
    )
    parser.add_argument("--beam-batch-size", type=int, default=None)
    parser.add_argument("--use-best", action="store_true")

    parser.add_argument("--prepare-data-only", action="store_true")
    parser.add_argument("--make-split", action="store_true")
    parser.add_argument("--mlflow-experiment", type=str, default=None)

    return parser


def _apply_combined_overrides(parameter_dict: dict, args: argparse.Namespace) -> None:
    """Overlay CLI hyperparameter flags onto the config dict (combined)."""
    if args.precision is not None:
        parameter_dict["precision"] = args.precision
    elif "precision" not in parameter_dict:
        parameter_dict["precision"] = "auto"

    overrides = {
        "batch_size": args.batch_size,
        "finetune_learning_rate": args.lr,
        "finetune_epochs": args.epochs,
        "warmup_epochs": args.warmup_epochs,
        "weight_decay": args.weight_decay,
        "grad_clip": args.grad_clip,
        "label_smoothing": args.label_smoothing,
        "early_stopping_patience": args.patience,
        "validation_interval": args.val_interval,
        "smiles_augmentation": args.smiles_aug,
    }
    for key, value in overrides.items():
        if value is not None:
            parameter_dict[key] = value


def _resolve_sample_counts(parameter_dict: dict, args: argparse.Namespace) -> dict:
    """Resolve sample counts with CLI > config > default precedence."""
    return {
        "sim_train_samples": args.sim_train_samples
        or parameter_dict.get("sim_train_samples", 500000),
        "real_train_samples": args.real_train_samples
        if args.real_train_samples is not None
        else parameter_dict.get("real_train_samples", 0),
        "sim_val_samples": args.sim_val_samples
        or parameter_dict.get("sim_val_samples", 2000),
        "sim_test_samples": args.sim_test_samples
        or parameter_dict.get("sim_test_samples", 2000),
        "real_val_samples": args.real_val_samples
        or parameter_dict.get("real_val_samples", 1000),
        "real_test_samples": args.real_test_samples
        or parameter_dict.get("real_test_samples", 1000),
    }


def _prepare_datasets(parameter_dict: dict, make_split: bool) -> None:
    """Ingest both CSVs into chunked datasets and create leak-checked splits."""
    from .data import DataProcessor, DatasetSplitter

    processor = DataProcessor(max_mz=1000, chunk_size=CHUNK_SIZE)

    sim_dataset = parameter_dict["sim_dataset"]
    sim_csv = parameter_dict.get("sim_csv_path", "GC-MS-Simulated-Data-2Mio.csv")
    sim_output_dir = Path(f"dataset/{sim_dataset}/complete")

    if not sim_output_dir.exists() or not (sim_output_dir / "metadata.pickle").exists():
        print(f"\n[Main] Preparing simulated dataset from {sim_csv}...")
        total = processor.load_and_save_csv_chunked(sim_csv, sim_output_dir)
        print(f"[Main] Simulated: {total} measurements")
    else:
        print("\n[Main] Simulated dataset already exists")
        with open(sim_output_dir / "metadata.pickle", "rb") as f:
            meta = pickle.load(f)
        print(f"[Main] Simulated: {meta['total_measurements']} measurements")

    real_dataset = parameter_dict["real_dataset"]
    real_csv = parameter_dict.get("real_csv_path", "combined_NIST_SPECTUS_both_filtered.csv")
    real_output_dir = Path(f"dataset/{real_dataset}/complete")

    if not real_output_dir.exists() or not (real_output_dir / "metadata.pickle").exists():
        print(f"\n[Main] Preparing real dataset from {real_csv}...")
        total = processor.load_and_save_csv_chunked(real_csv, real_output_dir)
        print(f"[Main] Real: {total} measurements")
    else:
        print("\n[Main] Real dataset already exists")
        with open(real_output_dir / "metadata.pickle", "rb") as f:
            meta = pickle.load(f)
        print(f"[Main] Real: {meta['total_measurements']} measurements")

    for ds_name, ds_split_cfg, ds_csv in [
        (sim_dataset, parameter_dict.get("sim_split", [0.8, 0.1, 0.1]), sim_csv),
        (
            real_dataset,
            parameter_dict.get("train_validate_test_split", [0.8, 0.1, 0.1]),
            real_csv,
        ),
    ]:
        train_dir = Path(f"dataset/{ds_name}/train")
        if (
            not train_dir.exists()
            or not (train_dir / "metadata.pickle").exists()
            or make_split
        ):
            print(f"\n[Main] Creating splits for {ds_name}...")
            split_params = {
                "split_dataset": ds_name,
                "train_validate_test_split": ds_split_cfg,
                "split_shuffle_seed": parameter_dict.get("split_shuffle_seed", 42),
            }
            splitter = DatasetSplitter(split_params, chunk_size=CHUNK_SIZE)
            splitter.make_new_split()
            if make_split:
                splitter.check_and_correct_data_leakages()
                if not splitter.final_dataset_check():
                    print(f"[Main] Data leakage in {ds_name}! Aborting.")
                    sys.exit(1)
                splitter.export_splits_to_csv(
                    original_csv_path=ds_csv,
                    output_dir=Path(f"dataset/{ds_name}/csv_splits"),
                )
                print(f"[Main] {ds_name} split completed")
        else:
            print(f"\n[Main] {ds_name} splits already exist")


def _run_standalone_evaluation(
    parameter_dict: dict, args: argparse.Namespace, samples: dict
) -> None:
    """Evaluate an already-trained combined model on val/test."""
    from .data.loaders import load_all_smiles_from_split, load_measurements_from_split
    from .evaluation import evaluate_combined_model

    real_dataset = parameter_dict["real_dataset"]
    sim_dataset = parameter_dict["sim_dataset"]

    model_dir = Path.cwd() / "model" / parameter_dict["model_name"]
    best_path = model_dir / "best_model.to"
    final_path = model_dir / "model.to"

    if args.use_best and best_path.exists():
        eval_model_path: Optional[Path] = best_path
    elif best_path.exists():
        eval_model_path = best_path
    elif final_path.exists():
        eval_model_path = final_path
    else:
        print(f"[Main] No model found in {model_dir}")
        sys.exit(1)

    print(f"[Main] Using model: {eval_model_path}")

    real_val_smiles = load_all_smiles_from_split(real_dataset, "validation")
    real_test_smiles = load_all_smiles_from_split(real_dataset, "test")
    excluded_smiles = real_val_smiles | real_test_smiles

    if args.eval_val:
        real_val_meas = load_measurements_from_split(
            real_dataset, "validation", max_samples=samples["real_val_samples"]
        )
        sim_val_meas = load_measurements_from_split(
            sim_dataset,
            "validation",
            max_samples=samples["sim_val_samples"],
            excluded_smiles=excluded_smiles,
        )
        evaluate_combined_model(
            parameter_dict, eval_model_path, "validation", real_val_meas, sim_val_meas
        )

    if args.eval_test:
        real_test_meas = load_measurements_from_split(
            real_dataset, "test", max_samples=samples["real_test_samples"]
        )
        sim_test_meas = load_measurements_from_split(
            sim_dataset,
            "test",
            max_samples=samples["sim_test_samples"],
            excluded_smiles=excluded_smiles,
        )
        evaluate_combined_model(
            parameter_dict, eval_model_path, "test", real_test_meas, sim_test_meas
        )


def _run_beam_search(parameter_dict: dict, args: argparse.Namespace) -> None:
    """Run beam-search evaluation against the real dataset splits."""
    from .inference import evaluate_beam_search

    print("\n[Main] Beam search evaluation...")
    ft_param = parameter_dict.copy()
    ft_param["train_dataset"] = parameter_dict["real_dataset"]
    ft_param["validation_dataset"] = parameter_dict["real_dataset"]
    ft_param["test_dataset"] = parameter_dict["real_dataset"]

    model_dir = Path.cwd() / "model" / parameter_dict["model_name"]
    best_path = model_dir / "best_model.to"
    final_path = model_dir / "model.to"
    model_path_override = str(best_path) if best_path.exists() else str(final_path)

    evaluate_beam_search(
        ft_param,
        subset=args.beam_subset,
        beam_width=args.beam_width,
        max_top_k=min(50, args.beam_width),
        model_path_override=model_path_override,
        batch_size_override=args.beam_batch_size,
    )
    print("[Main] Beam search completed")


def combined_main(argv: Optional[list] = None) -> None:
    """Entry point for the combined (simulated + real) workflow."""
    # Parse arguments *before* importing heavy dependencies so that
    # ``--help`` and argument validation work even without torch installed.
    parser = _build_combined_parser()
    args = parser.parse_args(argv)

    import json

    from .training import train_combined
    from .utils.performance import configure_for_speed

    configure_for_speed()

    with open(args.config, "r") as f:
        parameter_dict = json.load(f)

    _apply_combined_overrides(parameter_dict, args)
    samples = _resolve_sample_counts(parameter_dict, args)

    print("\n" + "=" * 80)
    print("GC-MS TRANSFORMER — COMBINED TRAINING")
    print("Simulated + Real data | SMILES augmentation on REAL ONLY")
    print("=" * 80)
    print(f"\nConfig: {args.config}")
    print(f"Model: {parameter_dict['model_name']}")
    print(f"Simulated dataset: {parameter_dict['sim_dataset']}")
    print(f"Real dataset: {parameter_dict['real_dataset']}")
    print(f"Precision: {parameter_dict.get('precision', 'auto')}")
    print("\nSample counts:")
    print(f"  Sim train:   {samples['sim_train_samples']}")
    print(f"  Real train:  {samples['real_train_samples']} (0 = all)")
    print(f"  Sim val:     {samples['sim_val_samples']}")
    print(f"  Sim test:    {samples['sim_test_samples']}")
    print(f"  Real val:    {samples['real_val_samples']}")
    print(f"  Real test:   {samples['real_test_samples']}")
    print(f"  SMILES aug:  {parameter_dict.get('smiles_augmentation', 1)}x (REAL ONLY)")

    if _HAS_MLFLOW:
        if args.mlflow_experiment:
            mlflow.set_experiment(args.mlflow_experiment)
        else:
            mlflow.set_experiment(parameter_dict.get("model_name", "gcms_combined"))

    _prepare_datasets(parameter_dict, make_split=args.make_split)

    if args.prepare_data_only:
        print("\n[Main] Data preparation done.")
        sys.exit(0)

    if args.train:
        print("\n[Main] Starting combined training...")
        train_combined(
            parameter_dict,
            sim_train_samples=samples["sim_train_samples"],
            real_train_samples=samples["real_train_samples"],
            sim_val_samples=samples["sim_val_samples"],
            sim_test_samples=samples["sim_test_samples"],
            real_val_samples=samples["real_val_samples"],
            real_test_samples=samples["real_test_samples"],
            eval_test_after=args.eval_test,
        )
        print("[Main] Training completed")

    if (args.eval_val or args.eval_test) and not args.train:
        _run_standalone_evaluation(parameter_dict, args, samples)

    if args.eval_beam:
        _run_beam_search(parameter_dict, args)

    print("\n[Main] All tasks completed successfully!")


# ======================================================================
# Simulated-only workflow
# ======================================================================

_DEFAULT_DATASET = "GC-MS-Simulated-Data-2Mio"
_DEFAULT_CSV = "GC-MS-Simulated-Data-2Mio.csv"


def _build_simulated_parser() -> argparse.ArgumentParser:
    """Construct the argument parser for the simulated-only workflow."""
    parser = argparse.ArgumentParser(
        description="Train and evaluate the IMPROVED Transformer model "
        "(simulated-only workflow)"
    )
    parser.add_argument("--config", "-c", required=True, help="Path to parameters.hjson file")
    parser.add_argument("--train", action="store_true", help="Train the model")
    parser.add_argument("--eval-val", action="store_true", help="Evaluate on validation set")
    parser.add_argument("--eval-test", action="store_true", help="Evaluate on test set")
    parser.add_argument("--eval-beam", action="store_true", help="Evaluate with beam search")
    parser.add_argument("--beam-width", type=int, default=50)
    parser.add_argument(
        "--beam-subset", type=str, default="test", choices=["test", "validation"]
    )
    parser.add_argument("--beam-batch-size", type=int, default=None)
    parser.add_argument("--make-split", action="store_true")
    parser.add_argument("--mlflow-experiment", type=str, default=None)
    parser.add_argument("--chunk-size", type=int, default=CHUNK_SIZE)
    parser.add_argument("--prepare-data-only", action="store_true")
    return parser


def simulated_main(argv: Optional[list] = None) -> None:
    """Entry point for the simulated-only baseline workflow."""
    # Parse arguments *before* importing heavy dependencies so that
    # ``--help`` and argument validation work even without torch installed.
    parser = _build_simulated_parser()
    args = parser.parse_args(argv)

    from .data import DataProcessor, DatasetSplitter
    from .evaluation import evaluate_model
    from .inference import evaluate_beam_search
    from .training import train_model
    from .utils.performance import configure_for_speed

    try:
        import hjson

        load_config = hjson.load
    except ImportError:
        import json

        load_config = json.load

    configure_for_speed()

    chunk_size_to_use = args.chunk_size
    print(f"[Main] Using chunk size: {chunk_size_to_use}")

    with open(args.config, "r") as f:
        parameter_dict = load_config(f)

    processor = DataProcessor(max_mz=1000, chunk_size=chunk_size_to_use)

    output_dir = Path(f"dataset/{_DEFAULT_DATASET}/complete")
    if not output_dir.exists() or not (output_dir / "metadata.pickle").exists():
        print("\n[Main] Creating chunked dataset...")
        processor.load_and_save_csv_chunked(_DEFAULT_CSV, output_dir)
    else:
        print("\n[Main] Complete dataset already exists.")
        with open(output_dir / "metadata.pickle", "rb") as f:
            metadata = pickle.load(f)
        print(f"[Main] Loaded: {metadata['total_measurements']} measurements")

    split_params = {
        "split_dataset": _DEFAULT_DATASET,
        "train_validate_test_split": [0.8, 0.1, 0.1],
        "split_shuffle_seed": 42,
    }

    train_dir = Path(f"dataset/{_DEFAULT_DATASET}/train")
    if (
        not train_dir.exists()
        or not (train_dir / "metadata.pickle").exists()
        or args.make_split
    ):
        print("\n[Main] Creating dataset splits...")
        splitter = DatasetSplitter(split_params, chunk_size=chunk_size_to_use)
        splitter.make_new_split()
        if args.make_split:
            splitter.check_and_correct_data_leakages()
            if not splitter.final_dataset_check():
                print("[Main] Data leakage detected! Aborting.")
                sys.exit(1)
    else:
        print("\n[Main] Dataset splits already exist.")

    if args.prepare_data_only:
        print("\n[Main] Data preparation completed.")
        sys.exit(0)

    if _HAS_MLFLOW:
        if args.mlflow_experiment:
            mlflow.set_experiment(args.mlflow_experiment)
        else:
            mlflow.set_experiment(parameter_dict.get("model_name", "improved_transformer"))

    model_path = Path.cwd().joinpath("model", parameter_dict["model_name"])
    model_path.mkdir(parents=True, exist_ok=True)
    (model_path / "analysis").mkdir(parents=True, exist_ok=True)
    (model_path / "epochs").mkdir(parents=True, exist_ok=True)

    if args.train:
        train_model(parameter_dict)

    if args.eval_val:
        evaluate_model(parameter_dict, subset="validation")

    if args.eval_test:
        evaluate_model(parameter_dict, subset="test")

    if args.eval_beam:
        evaluate_beam_search(
            parameter_dict,
            subset=args.beam_subset,
            beam_width=args.beam_width,
            max_top_k=min(50, args.beam_width),
            batch_size_override=args.beam_batch_size,
        )

    print("[Main] All tasks completed successfully!")


# ======================================================================
# Top-k sampling + reranking workflow
# ======================================================================


def _build_topk_rerank_parser() -> argparse.ArgumentParser:
    """Construct the argument parser for the top-k rerank workflow."""
    # Kept in sync with gcms_transformer.inference.reranking.RERANK_MODES.
    # Inlined (rather than imported) so ``--help`` works without torch.
    rerank_modes = ["frequency_only", "hierarchical", "freq_first"]

    parser = argparse.ArgumentParser(
        description="Top-k sampling + frequency/formula/MW reranking (fast)."
    )
    parser.add_argument("--config", "-c", required=True, help="Path to config JSON file")
    parser.add_argument("--input", "-i", required=True, help="Input CSV (SMILES + SPECTRUM)")
    parser.add_argument("--output", "-o", default="topk_rerank_out", help="Output directory")
    parser.add_argument("--model-path", default=None, help="Explicit checkpoint path")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Outer batch (spectra per encoder pass). "
        "Effective decoder batch = batch_size x num_samples.",
    )
    parser.add_argument(
        "--num-samples", type=int, default=100, help="Stochastic samples per spectrum."
    )
    parser.add_argument(
        "--sampling-top-k", type=int, default=5, help="Top-k vocab filter in the sampler."
    )
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument(
        "--top-k", type=int, default=10, help="Number of final ranked candidates to evaluate."
    )
    parser.add_argument("--rerank-mode", choices=rerank_modes, default="hierarchical")
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--target-bn",
        type=int,
        default=512,
        help="Target effective decoder batch B x N when --batch-size is omitted.",
    )
    parser.add_argument(
        "--no-progress", action="store_true", help="Disable progress bars."
    )
    return parser


def topk_rerank_main(argv: Optional[list] = None) -> None:
    """Entry point for the top-k sampling + reranking workflow."""
    # Parse arguments *before* importing heavy dependencies so that
    # ``--help`` and argument validation work even without torch installed.
    parser = _build_topk_rerank_parser()
    args = parser.parse_args(argv)

    import json

    from .evaluation.topk_rerank import TopKRerankConfig, run_topk_rerank_evaluation

    with open(args.config, "r") as f:
        parameter_dict = json.load(f)

    config = TopKRerankConfig(
        config_path=args.config,
        input_csv=args.input,
        output_dir=args.output,
        model_path=args.model_path,
        batch_size=args.batch_size,
        num_samples=args.num_samples,
        sampling_top_k=args.sampling_top_k,
        temperature=args.temperature,
        top_k=args.top_k,
        rerank_mode=args.rerank_mode,
        max_rows=args.max_rows,
        seed=args.seed,
        target_bn=args.target_bn,
        show_progress=not args.no_progress,
    )
    run_topk_rerank_evaluation(parameter_dict, config)
