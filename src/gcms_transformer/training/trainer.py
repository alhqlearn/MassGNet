"""Simulated-only training loop (:func:`train_model`).

This is the original single-dataset training path. It streams batches from a
:class:`~gcms_transformer.data.batching.BatchGenerator`, trains with automatic
mixed precision, a fused AdamW optimizer and optional gradient accumulation,
and periodically validates with autoregressive greedy decoding.

The *combined* (simulated + real) workflow lives in
:mod:`gcms_transformer.training.combined_trainer`; prefer that for the main
experiments. This function is retained for reproducing the simulated-only
baseline and expects config keys (``train_dataset``, ``epochs``,
``learning_rate``, ``learning_rate_scheduler`` …) that are specific to that
path.
"""

from __future__ import annotations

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
from ..data.batching import BatchGenerator
from ..data.spectrum import SpectrumUtils
from ..data.tokenizer import SmilesTokenizer
from ..evaluation.metrics import (
    compute_accuracy_from_predictions,
    compute_validation_metrics,
)
from ..models.losses import LabelSmoothingCrossEntropy
from ..models.transformer import ImprovedTransformer
from ..utils.performance import amp_context, configure_for_speed, get_amp_dtype
from .schedulers import LRScheduler

__all__ = ["train_model"]


def train_model(parameter_dict: ParameterDict) -> None:
    """Train the transformer on a single (simulated) dataset.

    Parameters
    ----------
    parameter_dict:
        Configuration dictionary. Required keys include ``model_name``,
        ``train_dataset``, ``epochs``, ``learning_rate``, ``batch_size`` and
        the model / tokenizer hyperparameters. Optional keys control
        validation cadence (``validation_interval``, ``validation_samples``),
        gradient handling (``grad_clip``, ``gradient_accumulation_steps``) and
        the LR schedule (``learning_rate_scheduler``, ``warmup_epochs`` …).

    Side Effects
    ------------
    Writes per-epoch checkpoints to ``model/<model_name>/epochs/``, the final
    weights to ``model/<model_name>/model.to``, a ``training_history.xlsx`` in
    the analysis directory, and logs params / metrics to MLflow when available.
    """
    print("[Training] Initializing OPTIMIZED training...")
    configure_for_speed()

    if _HAS_MLFLOW:
        mlflow.start_run(run_name=parameter_dict.get("model_name", "improved_transformer"))

    validation_interval = parameter_dict.get("validation_interval", 25)
    validation_samples = parameter_dict.get("validation_samples", 500)
    grad_clip = parameter_dict.get("grad_clip", 1.0)
    grad_accum_steps = parameter_dict.get("gradient_accumulation_steps", 1)

    if _HAS_MLFLOW:
        mlflow.log_params(
            {
                "epochs": parameter_dict["epochs"],
                "learning_rate": parameter_dict["learning_rate"],
                "batch_size": parameter_dict["batch_size"],
                "model_name": parameter_dict["model_name"],
                "train_dataset": parameter_dict["train_dataset"],
                "label_smoothing": parameter_dict.get("label_smoothing", 0.1),
                "src_vocab_size": parameter_dict["src_vocab_size"],
                "src_max_length": parameter_dict["src_max_length"],
                "tgt_max_length": parameter_dict["tgt_max_length"],
                "d_model": parameter_dict["d_model"],
                "n_encoder_layer": parameter_dict.get("n_encoder_layer", 6),
                "n_decoder_layer": parameter_dict.get("n_decoder_layer", 6),
                "n_heads": parameter_dict["n_heads"],
                "dropout": parameter_dict["dropout"],
                "learning_rate_scheduler": parameter_dict.get(
                    "learning_rate_scheduler", "warmup"
                ),
                "warmup_epochs": parameter_dict.get("warmup_epochs", 1),
                "validation_interval": validation_interval,
                "validation_samples": validation_samples,
                "gradient_clip": grad_clip,
                "gradient_accumulation_steps": grad_accum_steps,
                "model_type": "ImprovedTransformer",
                "mixed_precision": "amp_auto",
            }
        )

    epochs = parameter_dict["epochs"]
    learning_rate = parameter_dict["learning_rate"]

    # --- Device setup ---
    gpu_count = 0
    if torch.cuda.is_available():
        gpu_count = torch.cuda.device_count()
        specified_gpu = parameter_dict.get("gpu", "cuda:0")
        gpu_id = int(specified_gpu.split(":")[-1]) if ":" in specified_gpu else 0
        if gpu_id >= gpu_count:
            gpu_id = 0
        device = torch.device(f"cuda:{gpu_id}")
        if gpu_count > 1:
            print(f"[Training] Multi-GPU detected: {gpu_count} GPUs available")
        else:
            torch.cuda.set_device(device)
            print(f"[Training] Using single GPU: {torch.cuda.get_device_name(device)}")
    else:
        device = torch.device("cpu")
        print("[Training] Using CPU")

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # --- AMP setup ---
    amp_dtype = get_amp_dtype(device)
    scaler = GradScaler(device=device.type, enabled=(amp_dtype == torch.float16))
    print(f"[Training] AMP dtype: {amp_dtype}, GradScaler: {scaler.is_enabled()}")

    model: nn.Module = ImprovedTransformer(parameter_dict).to(device)

    if torch.cuda.is_available() and gpu_count > 1:
        primary_gpu_id = device.index if device.index is not None else 0
        device_ids = list(range(gpu_count))
        if primary_gpu_id != 0 and primary_gpu_id in device_ids:
            device_ids.remove(primary_gpu_id)
            device_ids.insert(0, primary_gpu_id)
        print(f"[Training] Enabling DataParallel on GPUs: {device_ids}")
        model = nn.DataParallel(model, device_ids=device_ids, output_device=primary_gpu_id)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Training] Model initiated with {total_params:,} trainable parameters!")

    # --- Checkpoint resume ---
    checkpoint = 1
    model_path = Path.cwd().joinpath("model", parameter_dict["model_name"])
    model_path.mkdir(parents=True, exist_ok=True)
    epochs_path = model_path / "epochs"
    epochs_path.mkdir(parents=True, exist_ok=True)

    if not (model_path / "model.to").is_file():
        for j in range(epochs, 0, -1):
            checkpoint_file = epochs_path / f"model_epoch_{j}.to"
            if checkpoint_file.is_file():
                try:
                    state_dict = torch.load(checkpoint_file, map_location=device)
                    model_to_load = (
                        model.module if isinstance(model, nn.DataParallel) else model
                    )
                    model_to_load.load_state_dict(state_dict)
                    checkpoint = j + 1
                    print(f"[Training] Resuming from epoch {j + 1}")
                    break
                except Exception as e:
                    print(f"[Training] Error loading checkpoint epoch {j}: {e}")
                    continue

    # --- Loss and optimizer ---
    loss_criterion = LabelSmoothingCrossEntropy(
        ignore_index=parameter_dict["tgt_padding_token_index"],
        epsilon=parameter_dict.get("label_smoothing", 0.1),
    )

    use_fused = device.type == "cuda" and hasattr(torch.optim.AdamW, "fused")
    optim_kwargs = dict(lr=learning_rate, betas=(0.9, 0.98), eps=1e-9, weight_decay=0.0001)
    if use_fused:
        try:
            optim = torch.optim.AdamW(model.parameters(), fused=True, **optim_kwargs)
            print("[Training] Using fused AdamW")
        except TypeError:
            optim = torch.optim.AdamW(model.parameters(), **optim_kwargs)
    else:
        optim = torch.optim.AdamW(model.parameters(), **optim_kwargs)

    scheduler = LRScheduler(optim, parameter_dict)

    bg = BatchGenerator(
        parameter_dict, dataset=parameter_dict["train_dataset"], subset="train"
    )
    tokenizer = SmilesTokenizer(parameter_dict)

    training_history = {
        "epoch": [],
        "loss": [],
        "lr": [],
        "train_accuracy": [],
        "train_valid_pct": [],
        "train_invalid_pct": [],
        "train_tanimoto": [],
    }

    model.train()
    start_time = time.time()

    print(f"[Training] Starting from epoch {checkpoint}...")
    print(f"[Training] Gradient clipping: {grad_clip}, Accumulation steps: {grad_accum_steps}")
    print(
        f"[Training] Validation every {validation_interval} epochs "
        f"on {validation_samples} samples"
    )

    for epoch in range(checkpoint, epochs + 1):
        epoch_start = time.time()
        batches_per_epoch = round(bg.get_set_size() / parameter_dict["batch_size"])
        epoch_losses = []

        epoch_preds = []
        epoch_true_smiles = []

        optim.zero_grad(set_to_none=True)

        for i, measurements_batch in enumerate(bg.next_batch()):
            smiles = [m.compound_smiles for m in measurements_batch]
            spectra = [m.spectrum.intensity_vector for m in measurements_batch]

            tokenized_smiles = [tokenizer.tokenize_smile(smile) for smile in smiles]

            mz_values, intensities = SpectrumUtils.batch_get_ordered_bins_with_intensities(
                parameter_dict, spectra
            )
            mz_values = mz_values.to(device, non_blocking=True)
            intensities = intensities.to(device, non_blocking=True)

            src = (mz_values, intensities)
            trg = torch.LongTensor(tokenized_smiles).to(device, non_blocking=True)

            trg_input = trg[:, :-1]
            targets = trg[:, 1:].contiguous().view(-1)

            with amp_context(device, amp_dtype):
                preds = model(src, trg_input)

            loss = loss_criterion(preds.float().view(-1, preds.size(-1)), targets)
            loss = loss / grad_accum_steps

            epoch_preds.append(preds.detach().cpu())
            epoch_true_smiles.extend(smiles)

            scaler.scale(loss).backward()

            if (i + 1) % grad_accum_steps == 0 or (i + 1) == batches_per_epoch:
                scaler.unscale_(optim)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optim)
                scaler.update()
                optim.zero_grad(set_to_none=True)
                scheduler.step()

            batch_loss = loss.item() * grad_accum_steps
            epoch_losses.append(batch_loss)

            if (i + 1) % round(max(batches_per_epoch / 5, 1)) == 0:
                elapsed_time = (time.time() - start_time) // 60
                current_lr = optim.param_groups[0]["lr"]
                print(
                    f"[Training] Time: {elapsed_time}m | Epoch: {epoch} | "
                    f"Batch: {i + 1}/{batches_per_epoch} | Loss: {batch_loss:.4f} | "
                    f"LR: {current_lr:.6f}"
                )

        # --- Training accuracy (subsample) ---
        max_samples_for_accuracy = 100
        if len(epoch_true_smiles) > max_samples_for_accuracy:
            sample_indices = np.random.choice(
                len(epoch_true_smiles), size=max_samples_for_accuracy, replace=False
            )
            sampled_preds_list = []
            for idx in sample_indices:
                b_idx = idx // parameter_dict["batch_size"]
                w_idx = idx % parameter_dict["batch_size"]
                if b_idx < len(epoch_preds):
                    sampled_preds_list.append(epoch_preds[b_idx][w_idx : w_idx + 1])
            if sampled_preds_list:
                sampled_preds = torch.cat(sampled_preds_list)
                sampled_true = [
                    epoch_true_smiles[i] for i in sample_indices[: len(sampled_preds_list)]
                ]
            else:
                sampled_preds = torch.cat(epoch_preds[:1])
                sampled_true = epoch_true_smiles[: parameter_dict["batch_size"]]
        else:
            sampled_preds = torch.cat(epoch_preds)
            sampled_true = epoch_true_smiles

        try:
            train_metrics = compute_accuracy_from_predictions(
                sampled_preds, sampled_true, tokenizer, parameter_dict["tgt_max_length"]
            )
        except Exception as e:
            print(f"[Training] Warning: accuracy error: {e}")
            train_metrics = {
                "accuracy": 0.0,
                "valid_pct": 0.0,
                "invalid_pct": 0.0,
                "avg_tanimoto": 0.0,
            }

        # --- Validation ---
        val_metrics = None
        if epoch % validation_interval == 0:
            try:
                model_for_eval = (
                    model.module if isinstance(model, nn.DataParallel) else model
                )
                val_metrics = compute_validation_metrics(
                    model_for_eval,
                    parameter_dict,
                    tokenizer,
                    device,
                    num_samples=validation_samples,
                )
                print(
                    f'[Training] Val Accuracy: {val_metrics["accuracy"]:.2f}% | '
                    f'Valid SMILES: {val_metrics["valid_pct"]:.1f}%'
                )
            except Exception as e:
                print(f"[Training] Warning: validation error: {e}")

        epoch_avg_loss = float(np.mean(epoch_losses))
        current_lr = optim.param_groups[0]["lr"]

        if _HAS_MLFLOW:
            metrics_to_log = {
                "train_loss": epoch_avg_loss,
                "learning_rate": current_lr,
                "train_accuracy": train_metrics["accuracy"],
                "train_valid_pct": train_metrics["valid_pct"],
                "train_tanimoto": train_metrics["avg_tanimoto"],
            }
            if val_metrics:
                metrics_to_log.update(
                    {
                        "validation_accuracy": val_metrics["accuracy"],
                        "validation_valid_pct": val_metrics["valid_pct"],
                        "validation_tanimoto": val_metrics["avg_tanimoto"],
                    }
                )
            mlflow.log_metrics(metrics_to_log, step=epoch)

        training_history["epoch"].append(epoch)
        training_history["loss"].append(epoch_avg_loss)
        training_history["lr"].append(current_lr)
        training_history["train_accuracy"].append(train_metrics["accuracy"])
        training_history["train_valid_pct"].append(train_metrics["valid_pct"])
        training_history["train_invalid_pct"].append(train_metrics.get("invalid_pct", 0.0))
        training_history["train_tanimoto"].append(train_metrics["avg_tanimoto"])

        epoch_time = round(time.time() - epoch_start)
        print(
            f"[Training] Epoch {epoch} in {epoch_time}s | Loss: {epoch_avg_loss:.4f} | "
            f'Acc: {train_metrics["accuracy"]:.2f}%'
        )

        model_to_save = model.module if isinstance(model, nn.DataParallel) else model
        torch.save(model_to_save.state_dict(), epochs_path / f"model_epoch_{epoch}.to")

        del epoch_preds, epoch_true_smiles
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # --- Save final ---
    model_to_save = model.module if isinstance(model, nn.DataParallel) else model
    torch.save(model_to_save.state_dict(), model_path / "model.to")
    if _HAS_MLFLOW:
        mlflow.pytorch.log_model(model_to_save, "model")

    history_df = pd.DataFrame(training_history)
    analysis_path = model_path / "analysis"
    analysis_path.mkdir(parents=True, exist_ok=True)
    history_df.to_excel(analysis_path / "training_history.xlsx", index=False)

    total_training_time = (time.time() - start_time) / 3600
    if _HAS_MLFLOW:
        mlflow.log_metric("total_training_time_hours", total_training_time)
    print(f"[Training] Completed! Total time: {total_training_time:.2f}h")
    if _HAS_MLFLOW:
        mlflow.end_run()
