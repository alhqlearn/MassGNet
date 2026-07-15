"""Combined simulated + real training loop (:func:`train_combined`).

This is the project's primary training workflow. It trains an
:class:`~gcms_transformer.models.transformer.ImprovedTransformer` from scratch
on a mixture of a large *simulated* dataset and a smaller *real-world* dataset,
with several production-grade safeguards:

Augmentation on real data only
    SMILES randomization (:func:`~gcms_transformer.data.augmentation.randomize_smiles`)
    is applied ``smiles_augmentation``× to real training samples and never to
    simulated ones.

Cross-dataset leakage guard
    Any real validation/test molecule that also appears in the real- or
    simulated-training pools is moved into real-training, guaranteeing leak-free
    evaluation sets (see
    :func:`~gcms_transformer.data.loaders.move_real_eval_leaks_into_real_train`).

Memory-frugal epoch ordering
    Each epoch builds a lightweight *index plan* of ``(source, idx, copy_id)``
    integer tuples and resolves the actual spectra/SMILES lazily, per batch,
    instead of materialising multi-GB augmented lists. This avoids the RSS creep
    that previously OOM-killed long runs.

Checkpoint safety
    Full checkpoints (model + optimizer + scheduler + early-stopping state) are
    saved every epoch and pruned to the most recent ``keep_last_n_checkpoints``
    to prevent disk-full crashes; ``best_model.to`` / ``model.to`` are kept
    separately and never pruned.
"""

from __future__ import annotations

import gc
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.amp import GradScaler

try:  # MLflow is optional.
    import mlflow

    _HAS_MLFLOW = True
except ImportError:  # pragma: no cover - depends on environment
    mlflow = None  # type: ignore[assignment]
    _HAS_MLFLOW = False

from ..config import ParameterDict
from ..data.augmentation import randomize_smiles
from ..data.loaders import (
    load_all_smiles_from_split,
    load_measurements_from_split,
    move_real_eval_leaks_into_real_train,
)
from ..data.spectrum import SpectrumUtils
from ..data.tokenizer import SmilesTokenizer
from ..evaluation.evaluator import evaluate_combined_model
from ..evaluation.metrics import run_dual_validation
from ..models.losses import LabelSmoothingCrossEntropy
from ..models.transformer import ImprovedTransformer
from ..utils.memory import prune_old_checkpoints, release_memory_to_os
from ..utils.performance import amp_context, configure_for_speed, get_amp_dtype
from .early_stopping import EarlyStopping
from .schedulers import WarmupCosineScheduler

__all__ = ["train_combined"]


def train_combined(
    parameter_dict: ParameterDict,
    sim_train_samples: int,
    real_train_samples: int,
    sim_val_samples: int,
    sim_test_samples: int,
    real_val_samples: int,
    real_test_samples: int,
    eval_test_after: bool = False,
) -> None:
    """Train the transformer from scratch on combined simulated + real data.

    Parameters
    ----------
    parameter_dict:
        Configuration dictionary (see ``configs/config_combined.json``). Must
        define ``sim_dataset``, ``real_dataset``, ``model_name`` and the model /
        training hyperparameters (``finetune_epochs``, ``batch_size`` …).
    sim_train_samples:
        Number of simulated training spectra to load.
    real_train_samples:
        Number of real training spectra to load (``0`` = use the entire real
        train split).
    sim_val_samples, sim_test_samples:
        Simulated validation / test sample caps.
    real_val_samples, real_test_samples:
        Real validation / test sample caps.
    eval_test_after:
        If ``True``, run a full test-set evaluation with the best (or final)
        model once training completes.

    Side Effects
    ------------
    Writes per-epoch checkpoints, ``best_model.to``, ``model.to``,
    ``training_history.csv`` and (optionally) test-set evaluation artifacts
    under ``model/<model_name>/``. Logs to MLflow when available.
    """
    print("\n" + "=" * 80)
    print("TRAINING FROM SCRATCH — COMBINED (Sim + Real)")
    print("SMILES augmentation: ONLY on real data")
    print("=" * 80)

    configure_for_speed()

    # --- Device ---
    device = torch.device(
        parameter_dict.get("gpu", "cuda:0") if torch.cuda.is_available() else "cpu"
    )
    print(f"\n[Train] Device: {device}")
    if torch.cuda.is_available():
        print(f"[Train] GPU: {torch.cuda.get_device_name(device)}")
        torch.cuda.empty_cache()

    # --- AMP ---
    precision = parameter_dict.get("precision", "auto")
    amp_dtype = get_amp_dtype(device, precision=precision)
    use_scaler = amp_dtype == torch.float16
    scaler = GradScaler(device=device.type, enabled=use_scaler)
    precision_str = (
        "fp32"
        if amp_dtype is None
        else ("bf16" if amp_dtype == torch.bfloat16 else "fp16")
    )
    print(f"[Train] Precision: {precision_str}, GradScaler: {use_scaler}")

    # --- Hyperparameters ---
    epochs = parameter_dict.get("finetune_epochs", 50)
    learning_rate = parameter_dict.get("finetune_learning_rate", 5e-4)
    batch_size = parameter_dict["batch_size"]
    grad_clip = parameter_dict.get("grad_clip", 1.0)
    label_smoothing = parameter_dict.get("label_smoothing", 0.1)
    warmup_epochs = parameter_dict.get("warmup_epochs", 5)
    validation_interval = parameter_dict.get("validation_interval", 2)
    weight_decay = parameter_dict.get("weight_decay", 0.01)
    early_stopping_patience = parameter_dict.get("early_stopping_patience", 20)
    eta_min = parameter_dict.get("eta_min", 1e-7)
    smiles_augmentation = parameter_dict.get("smiles_augmentation", 1)
    keep_last_n_checkpoints = parameter_dict.get("keep_last_n_checkpoints", 3)

    sim_dataset = parameter_dict["sim_dataset"]
    real_dataset = parameter_dict["real_dataset"]

    print("\n[Train] Configuration:")
    print(f"  Simulated dataset:    {sim_dataset}")
    print(f"  Real dataset:         {real_dataset}")
    print(f"  Sim train samples:    {sim_train_samples}")
    print(f"  Real train samples:   {real_train_samples} (0 = use all from train split)")
    print(f"  Sim val samples:      {sim_val_samples}")
    print(f"  Sim test samples:     {sim_test_samples}")
    print(f"  Real val samples:     {real_val_samples}")
    print(f"  Real test samples:    {real_test_samples}")
    print(f"  Epochs:               {epochs}")
    print(f"  Learning rate:        {learning_rate}")
    print(f"  Warmup epochs:        {warmup_epochs}")
    print(f"  Batch size:           {batch_size}")
    print(f"  SMILES augmentation:  {smiles_augmentation}x (REAL DATA ONLY)")
    print(f"  Grad clip:            {grad_clip}")
    print(f"  Label smoothing:      {label_smoothing}")
    print(f"  Weight decay:         {weight_decay}")
    print(f"  Early stop patience:  {early_stopping_patience}")
    print(f"  Validation every:     {validation_interval} epochs")
    print(f"  Precision:            {precision_str}")
    print(f"  LR schedule:          warmup({warmup_epochs}ep) -> cosine(eta_min={eta_min})")

    # --- Step 1: real val/test SMILES to exclude from simulated training ---
    print("\n[Train] Loading real val/test SMILES for exclusion filter...")
    real_val_smiles = load_all_smiles_from_split(real_dataset, "validation")
    real_test_smiles = load_all_smiles_from_split(real_dataset, "test")
    excluded_smiles = real_val_smiles | real_test_smiles
    print(
        f"[Train] Excluded SMILES: {len(excluded_smiles)} "
        f"(val: {len(real_val_smiles)}, test: {len(real_test_smiles)})"
    )

    # --- Step 2: simulated training data ---
    # We intentionally keep all simulated training data; any real val/test
    # molecule that also appears here is MOVED into real-train by the leakage
    # guard below rather than dropped.
    print(f"\n[Train] Loading simulated training data ({sim_train_samples} samples)...")
    sim_train_measurements = load_measurements_from_split(
        sim_dataset, "train", max_samples=sim_train_samples
    )
    print(f"[Train] Simulated training: {len(sim_train_measurements)} samples loaded")

    # --- Step 3: real training data ---
    print("\n[Train] Loading real training data...")
    real_train_max = real_train_samples if real_train_samples > 0 else None
    real_train_measurements = load_measurements_from_split(
        real_dataset,
        "train",
        max_samples=real_train_max,
        excluded_smiles=None,  # Real train split already excludes real val/test
    )
    print(f"[Train] Real training: {len(real_train_measurements)} samples loaded")

    # --- Step 4: validation/test samples ---
    print("\n[Train] Loading validation/test samples...")

    real_val_measurements = load_measurements_from_split(
        real_dataset, "validation", max_samples=real_val_samples
    )
    print(f"[Train] Real validation: {len(real_val_measurements)} samples")

    real_test_measurements = load_measurements_from_split(
        real_dataset, "test", max_samples=real_test_samples
    )
    print(f"[Train] Real test: {len(real_test_measurements)} samples")

    sim_val_measurements = load_measurements_from_split(
        sim_dataset, "validation", max_samples=sim_val_samples, excluded_smiles=excluded_smiles
    )
    print(f"[Train] Sim validation: {len(sim_val_measurements)} samples")

    sim_test_measurements = load_measurements_from_split(
        sim_dataset, "test", max_samples=sim_test_samples, excluded_smiles=excluded_smiles
    )
    print(f"[Train] Sim test: {len(sim_test_measurements)} samples")

    # --- Cross-dataset leakage guard ---
    print(
        "\n[Train] Leakage guard: making real test/val unique vs "
        "(real-train + sim-train)..."
    )
    (
        real_train_measurements,
        real_val_measurements,
        real_test_measurements,
        leak_report,
    ) = move_real_eval_leaks_into_real_train(
        sim_train_measurements,
        real_train_measurements,
        real_val_measurements,
        real_test_measurements,
    )
    print(
        f"[Train] Moved {leak_report['moved_test']} real-TEST + "
        f"{leak_report['moved_val']} real-VAL molecule(s) into real-train "
        f"(found in real-train or sim-train)."
    )
    print(
        f"[Train] After guard — real train: {leak_report['real_train_after']}, "
        f"real val: {leak_report['real_val_after']}, "
        f"real test: {leak_report['real_test_after']}"
    )

    # --- Effective training size (sim: no aug; real: Nx aug) ---
    sim_effective = len(sim_train_measurements)
    real_effective = len(real_train_measurements) * smiles_augmentation
    total_effective = sim_effective + real_effective

    print("\n[Train] Effective training samples per epoch:")
    print(f"  Simulated (no aug):             {sim_effective}")
    print(f"  Real ({smiles_augmentation}x aug):                {real_effective}")
    print(f"  Total:                          {total_effective}")

    # --- Model ---
    model: nn.Module = ImprovedTransformer(parameter_dict).to(device)

    gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if torch.cuda.is_available() and gpu_count > 1:
        primary_gpu_id = device.index if device.index is not None else 0
        device_ids = list(range(gpu_count))
        if primary_gpu_id != 0 and primary_gpu_id in device_ids:
            device_ids.remove(primary_gpu_id)
            device_ids.insert(0, primary_gpu_id)
        print(f"[Train] DataParallel on GPUs: {device_ids}")
        model = nn.DataParallel(model, device_ids=device_ids, output_device=primary_gpu_id)
        model_unwrapped = model.module
    else:
        model_unwrapped = model

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Train] Model: {total_params:,} trainable parameters")

    # --- Model directory ---
    model_path = Path.cwd() / "model" / parameter_dict["model_name"]
    model_path.mkdir(parents=True, exist_ok=True)
    (model_path / "analysis").mkdir(parents=True, exist_ok=True)
    (model_path / "epochs").mkdir(parents=True, exist_ok=True)
    epochs_path = model_path / "epochs"

    # --- Resume from checkpoint ---
    checkpoint_epoch = 1
    resumed_checkpoint = None
    for j in range(epochs, 0, -1):
        checkpoint_file = epochs_path / f"model_epoch_{j}.to"
        if checkpoint_file.is_file():
            try:
                ckpt = torch.load(checkpoint_file, map_location=device)
                if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
                    model_unwrapped.load_state_dict(ckpt["model_state_dict"])
                    resumed_checkpoint = ckpt
                else:
                    model_unwrapped.load_state_dict(ckpt)
                checkpoint_epoch = j + 1
                print(f"[Train] Resuming from epoch {checkpoint_epoch}")
            except Exception as e:
                print(f"[Train] Error loading checkpoint epoch {j}: {e}")
                continue
            break

    # --- Loss ---
    loss_criterion = LabelSmoothingCrossEntropy(
        ignore_index=parameter_dict["tgt_padding_token_index"],
        epsilon=label_smoothing,
    )

    # --- Optimizer (fused AdamW when on CUDA) ---
    optim_kwargs = dict(
        lr=learning_rate, betas=(0.9, 0.98), eps=1e-9, weight_decay=weight_decay
    )
    use_fused = device.type == "cuda"
    if use_fused:
        try:
            optim = torch.optim.AdamW(model.parameters(), fused=True, **optim_kwargs)
            print("[Train] Using fused AdamW optimizer")
        except TypeError:
            optim = torch.optim.AdamW(model.parameters(), **optim_kwargs)
    else:
        optim = torch.optim.AdamW(model.parameters(), **optim_kwargs)

    tokenizer = SmilesTokenizer(parameter_dict)

    # --- LR schedule ---
    steps_per_epoch = max(1, math.ceil(total_effective / batch_size))
    total_steps = steps_per_epoch * epochs
    warmup_steps = steps_per_epoch * warmup_epochs
    scheduler = WarmupCosineScheduler(optim, warmup_steps, total_steps, eta_min=eta_min)

    print(
        f"[Train] Steps/epoch: {steps_per_epoch}, "
        f"Total: {total_steps}, Warmup: {warmup_steps}"
    )

    # --- MLflow ---
    if _HAS_MLFLOW:
        mlflow.start_run(run_name=f"combined_{parameter_dict['model_name']}")
        mlflow.log_params(
            {
                "method": "combined_from_scratch",
                "model_name": parameter_dict["model_name"],
                "sim_dataset": sim_dataset,
                "real_dataset": real_dataset,
                "sim_train_samples": len(sim_train_measurements),
                "real_train_samples": len(real_train_measurements),
                "sim_val_samples": len(sim_val_measurements),
                "sim_test_samples": len(sim_test_measurements),
                "real_val_samples": len(real_val_measurements),
                "real_test_samples": len(real_test_measurements),
                "smiles_augmentation": smiles_augmentation,
                "augmentation_target": "real_only",
                "total_effective_train": total_effective,
                "epochs": epochs,
                "lr": learning_rate,
                "batch_size": batch_size,
                "warmup_epochs": warmup_epochs,
                "weight_decay": weight_decay,
                "label_smoothing": label_smoothing,
                "grad_clip": grad_clip,
                "precision": precision_str,
            }
        )

    # --- Early stopping ---
    early_stopper = EarlyStopping(patience=early_stopping_patience, mode="max")

    # --- Training history ---
    training_history = {
        "epoch": [],
        "loss": [],
        "lr": [],
        "real_val_accuracy": [],
        "real_val_formula_match": [],
        "real_val_valid_pct": [],
        "real_val_tanimoto": [],
        "sim_val_accuracy": [],
        "sim_val_formula_match": [],
        "sim_val_valid_pct": [],
        "sim_val_tanimoto": [],
    }

    best_val_accuracy = 0.0
    best_epoch = 0

    # --- Restore optimizer / scheduler / early-stopping state on resume ---
    if checkpoint_epoch > 1:
        if resumed_checkpoint and "optimizer_state_dict" in resumed_checkpoint:
            optim.load_state_dict(resumed_checkpoint["optimizer_state_dict"])
            scheduler.current_step = resumed_checkpoint["scheduler_current_step"]
            best_val_accuracy = resumed_checkpoint.get("best_val_accuracy", 0.0)
            best_epoch = resumed_checkpoint.get("best_epoch", 0)
            early_stopper.best_value = resumed_checkpoint.get(
                "early_stopper_best_value", None
            )
            early_stopper.counter = resumed_checkpoint.get("early_stopper_counter", 0)
            print("[Train] Restored optimizer + scheduler + early stopping from checkpoint")
        else:
            scheduler.current_step = (checkpoint_epoch - 1) * steps_per_epoch
        for pg, base_lr in zip(optim.param_groups, scheduler.base_lrs):
            pg["lr"] = scheduler._get_lr(base_lr)
        print(
            f"[Train] Scheduler step: {scheduler.current_step}, "
            f'LR: {optim.param_groups[0]["lr"]:.2e}'
        )

    model.train()
    start_time = time.time()

    print(f"\n[Train] Starting training from epoch {checkpoint_epoch}...\n")

    epoch = checkpoint_epoch - 1  # guards final-save prints if loop body never runs
    for epoch in range(checkpoint_epoch, epochs + 1):
        epoch_start = time.time()
        epoch_losses = []
        batches_per_epoch = steps_per_epoch

        optim.zero_grad(set_to_none=True)

        # -----------------------------------------------------------------
        # Build a memory-frugal INDEX PLAN of (source, idx, copy_id) tuples:
        #   source 0 = simulated (no augmentation, copy_id always 0)
        #   source 1 = real      (copy_id 0 = original; >0 = randomized SMILES)
        # Real indices are repeated ``smiles_augmentation`` times. Actual data
        # is resolved lazily per batch so no giant per-epoch lists are built.
        # -----------------------------------------------------------------
        gc.collect()

        n_sim = len(sim_train_measurements)
        n_real = len(real_train_measurements)
        reps = max(1, smiles_augmentation)

        index_plan = [(0, i, 0) for i in range(n_sim)]
        if n_real > 0:
            for c in range(reps):
                index_plan.extend((1, j, c) for j in range(n_real))
        random.shuffle(index_plan)

        total_samples = len(index_plan)
        batch_count = 0

        for sub_start in range(0, total_samples, batch_size):
            sub_end = min(sub_start + batch_size, total_samples)
            plan_slice = index_plan[sub_start:sub_end]

            # Resolve batch lazily — references existing spectra, no big copies.
            sub_smiles = []
            sub_spectra = []
            for source, idx, copy_id in plan_slice:
                if source == 0:
                    m = sim_train_measurements[idx]
                    sub_smiles.append(m.compound_smiles)
                else:
                    m = real_train_measurements[idx]
                    if smiles_augmentation > 1 and copy_id > 0:
                        sub_smiles.append(randomize_smiles(m.compound_smiles))
                    else:
                        sub_smiles.append(m.compound_smiles)
                sub_spectra.append(m.spectrum.intensity_vector)

            tokenized_smiles = [tokenizer.tokenize_smile(s) for s in sub_smiles]

            mz_values, intensities = SpectrumUtils.batch_get_ordered_bins_with_intensities(
                parameter_dict, sub_spectra
            )
            mz_values = mz_values.to(device, non_blocking=True)
            intensities = intensities.to(device, non_blocking=True)
            src = (mz_values, intensities)
            trg = torch.LongTensor(tokenized_smiles).to(device, non_blocking=True)

            trg_input = trg[:, :-1]
            targets = trg[:, 1:].contiguous().view(-1)

            if amp_dtype is not None:
                with amp_context(device, amp_dtype):
                    preds = model(src, trg_input)
                loss = loss_criterion(preds.float().view(-1, preds.size(-1)), targets)
            else:
                preds = model(src, trg_input)
                loss = loss_criterion(preds.view(-1, preds.size(-1)), targets)

            optim.zero_grad(set_to_none=True)
            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optim)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optim)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optim.step()

            scheduler.step()

            batch_loss = loss.item()
            epoch_losses.append(batch_loss)
            batch_count += 1

            if batch_count % max(batches_per_epoch // 5, 1) == 0:
                elapsed = (time.time() - start_time) // 60
                current_lr = optim.param_groups[0]["lr"]
                print(
                    f"[Train] Time: {elapsed}m | Epoch: {epoch} | "
                    f"Batch: {batch_count}/{batches_per_epoch} | "
                    f"Loss: {batch_loss:.4f} | LR: {current_lr:.2e}"
                )

        # Free the epoch's index plan and hand memory back to the OS.
        del index_plan
        gc.collect()
        release_memory_to_os()

        # --- Epoch summary ---
        avg_loss = float(np.mean(epoch_losses))
        current_lr = optim.param_groups[0]["lr"]
        epoch_time = (time.time() - epoch_start) / 60

        print(
            f"\n[Train] Epoch {epoch} completed in {epoch_time:.1f} min | "
            f"Avg loss: {avg_loss:.4f} | LR: {current_lr:.2e}"
        )

        # --- Dual validation ---
        real_val_met = None
        sim_val_met = None
        if epoch % validation_interval == 0:
            print("[Train] Running dual validation...")
            real_val_met, sim_val_met = run_dual_validation(
                model,
                parameter_dict,
                tokenizer,
                device,
                real_val_measurements,
                sim_val_measurements,
            )
            model.train()

            combined_acc = real_val_met["accuracy"]
            if combined_acc > best_val_accuracy:
                best_val_accuracy = combined_acc
                best_epoch = epoch
                best_model_path = model_path / "best_model.to"
                torch.save(model_unwrapped.state_dict(), best_model_path)
                print(
                    f"[Train] ★ New best model! Real val accuracy: "
                    f"{best_val_accuracy:.2f}% (epoch {epoch})"
                )

            if early_stopper(combined_acc):
                print(
                    f"\n[Train] Early stopping at epoch {epoch} "
                    f"(no improvement for {early_stopping_patience} epochs)"
                )
                print(
                    f"[Train] Best epoch: {best_epoch}, "
                    f"best real val acc: {best_val_accuracy:.2f}%"
                )

        # --- Log history ---
        training_history["epoch"].append(epoch)
        training_history["loss"].append(avg_loss)
        training_history["lr"].append(current_lr)

        if real_val_met:
            training_history["real_val_accuracy"].append(real_val_met["accuracy"])
            training_history["real_val_formula_match"].append(
                real_val_met["formula_match_pct"]
            )
            training_history["real_val_valid_pct"].append(real_val_met["valid_pct"])
            training_history["real_val_tanimoto"].append(real_val_met["avg_tanimoto"])
        else:
            training_history["real_val_accuracy"].append(None)
            training_history["real_val_formula_match"].append(None)
            training_history["real_val_valid_pct"].append(None)
            training_history["real_val_tanimoto"].append(None)

        if sim_val_met:
            training_history["sim_val_accuracy"].append(sim_val_met["accuracy"])
            training_history["sim_val_formula_match"].append(
                sim_val_met["formula_match_pct"]
            )
            training_history["sim_val_valid_pct"].append(sim_val_met["valid_pct"])
            training_history["sim_val_tanimoto"].append(sim_val_met["avg_tanimoto"])
        else:
            training_history["sim_val_accuracy"].append(None)
            training_history["sim_val_formula_match"].append(None)
            training_history["sim_val_valid_pct"].append(None)
            training_history["sim_val_tanimoto"].append(None)

        if _HAS_MLFLOW:
            mlflow_metrics = {"loss": avg_loss, "learning_rate": current_lr}
            if real_val_met:
                mlflow_metrics.update(
                    {
                        "real_val_accuracy": real_val_met["accuracy"],
                        "real_val_formula_match": real_val_met["formula_match_pct"],
                        "real_val_valid_pct": real_val_met["valid_pct"],
                        "real_val_tanimoto": real_val_met["avg_tanimoto"],
                    }
                )
            if sim_val_met:
                mlflow_metrics.update(
                    {
                        "sim_val_accuracy": sim_val_met["accuracy"],
                        "sim_val_formula_match": sim_val_met["formula_match_pct"],
                        "sim_val_valid_pct": sim_val_met["valid_pct"],
                        "sim_val_tanimoto": sim_val_met["avg_tanimoto"],
                    }
                )
            mlflow.log_metrics(mlflow_metrics, step=epoch)

        # --- Save checkpoint (full state) ---
        torch.save(
            {
                "model_state_dict": model_unwrapped.state_dict(),
                "optimizer_state_dict": optim.state_dict(),
                "scheduler_current_step": scheduler.current_step,
                "best_val_accuracy": best_val_accuracy,
                "best_epoch": best_epoch,
                "early_stopper_counter": early_stopper.counter,
                "early_stopper_best_value": early_stopper.best_value,
                "epoch": epoch,
            },
            epochs_path / f"model_epoch_{epoch}.to",
        )

        # Keep only the most recent N per-epoch checkpoints (disk-safety).
        prune_old_checkpoints(epochs_path, keep_last_n_checkpoints)

        # --- Save training history ---
        history_df = pd.DataFrame(training_history)
        history_df.to_csv(model_path / "training_history.csv", index=False)

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        print("")

        if early_stopper.should_stop:
            break

    # --- Save final model ---
    final_model_path = model_path / "model.to"
    torch.save(model_unwrapped.state_dict(), final_model_path)
    print(f"\n[Train] Final model (epoch {epoch}) saved to {final_model_path}")

    if best_epoch > 0:
        print(
            f"[Train] Best model (epoch {best_epoch}, "
            f'real_val_acc={best_val_accuracy:.2f}%) at {model_path / "best_model.to"}'
        )

    if _HAS_MLFLOW:
        mlflow.pytorch.log_model(model_unwrapped, "model")

    total_time = time.time() - start_time
    print(f"[Train] Total training time: {total_time / 3600:.2f} hours")
    if _HAS_MLFLOW:
        mlflow.log_metric("total_training_time_hours", total_time / 3600)
        mlflow.log_metric("best_epoch", best_epoch)
        mlflow.log_metric("best_real_val_accuracy", best_val_accuracy)

    # --- Post-training test evaluation ---
    if eval_test_after:
        print("\n[Train] Running post-training test evaluation...")
        if best_epoch > 0 and (model_path / "best_model.to").exists():
            eval_model_path = model_path / "best_model.to"
            print(f"[Train] Using best model (epoch {best_epoch})")
        else:
            eval_model_path = final_model_path

        evaluate_combined_model(
            parameter_dict,
            eval_model_path,
            "test",
            real_test_measurements,
            sim_test_measurements,
        )

    if _HAS_MLFLOW:
        mlflow.end_run()

    print("\n" + "=" * 80)
    print("COMBINED TRAINING COMPLETED")
    print(f"Best epoch: {best_epoch} | Best real val accuracy: {best_val_accuracy:.2f}%")
    print("=" * 80 + "\n")
