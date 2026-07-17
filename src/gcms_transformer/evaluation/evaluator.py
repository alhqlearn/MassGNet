"""Full model evaluation with per-sample Excel reports.

Two evaluation entry points are provided, mirroring the two training
workflows:

:func:`evaluate_model`
    The *simulated-only* workflow. Loads ``model.to`` for a configured model,
    streams the requested subset through the :class:`BatchGenerator`, and
    writes ``evaluation_<subset>_<dataset>.xlsx`` plus a top-1 accuracy text
    summary. Logs metrics to MLflow.

:func:`evaluate_combined_model`
    The *combined* (sim + real) workflow. Takes explicit lists of real and
    simulated measurements, evaluates each separately, and writes one Excel
    workbook and one text summary per subset/label.

Both produce the same per-sample columns (true/predicted SMILES, formula,
molecular weight, Tanimoto similarity and exact-match flags) so downstream
analysis notebooks can treat their outputs uniformly.
"""

from __future__ import annotations

import time
from collections import OrderedDict
from pathlib import Path
from typing import List

import pandas as pd
import torch

from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, rdMolDescriptors

try:  # MLflow is optional; evaluation works without a tracking server.
    import mlflow

    _HAS_MLFLOW = True
except ImportError:  # pragma: no cover - depends on environment
    mlflow = None  # type: ignore[assignment]
    _HAS_MLFLOW = False

from ..config import ParameterDict
from ..data.batching import BatchGenerator
from ..data.tokenizer import SmilesTokenizer
from ..inference.greedy import greedy_decoding_run
from ..models.transformer import ImprovedTransformer
from .metrics import clean_detokenized_smiles

__all__ = ["evaluate_model", "evaluate_combined_model"]


def _load_state_dict_stripped(
    model: torch.nn.Module, model_path: Path, device: torch.device
) -> None:
    """Load a checkpoint, stripping any ``module.`` DataParallel prefix."""
    state_dict = torch.load(model_path, map_location=device)
    clean = OrderedDict()
    for key, value in state_dict.items():
        clean[key[7:] if key.startswith("module.") else key] = value
    model.load_state_dict(clean)


def evaluate_model(parameter_dict: ParameterDict, subset: str = "validation") -> None:
    """Evaluate a model on a subset of a single dataset (simulated workflow).

    Parameters
    ----------
    parameter_dict:
        Configuration dictionary. Must define ``<subset>_dataset`` (e.g.
        ``validation_dataset``), ``model_name`` and the usual model / tokenizer
        keys.
    subset:
        One of ``"validation"`` or ``"test"``.

    Side Effects
    ------------
    Writes ``evaluation_<subset>_<dataset>.xlsx`` and
    ``top_1_accuracy_<subset>_<dataset>.txt`` under
    ``model/<model_name>/analysis`` and logs summary metrics to MLflow.
    """
    print(f"[Evaluation] Evaluating on {subset} set...")

    should_end_run = False
    if _HAS_MLFLOW:
        active_run = mlflow.active_run()
        if active_run is None:
            mlflow.start_run(run_name=f"{parameter_dict['model_name']}_{subset}_eval")
            should_end_run = True

    if torch.cuda.is_available():
        gpu_device = parameter_dict.get("gpu", "cuda:0")
        if torch.cuda.device_count() == 1:
            device = torch.device(gpu_device)
        else:
            device = torch.device("cuda:0")
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")

    model = ImprovedTransformer(parameter_dict).to(device)
    model_path = Path.cwd().joinpath("model", parameter_dict["model_name"], "model.to")

    if not model_path.exists():
        raise FileNotFoundError(f"[Evaluation] Model file not found: {model_path}")

    _load_state_dict_stripped(model, model_path, device)
    print(f"[Evaluation] Model loaded from: {model_path}")
    model.eval()

    tokenizer = SmilesTokenizer(parameter_dict)

    exact_matches = 0
    eval_dict = {
        "true_smiles": [],
        "predicted_smiles": [],
        "exact_match": [],
        "true_formula": [],
        "predicted_formula": [],
        "is_isomer": [],
        "true_weight": [],
        "predicted_weight": [],
        "weight_diff": [],
        "tanimoto_similarity": [],
    }

    evaluation_dataset = parameter_dict[f"{subset}_dataset"]
    bg = BatchGenerator(parameter_dict, dataset=evaluation_dataset, subset=subset)

    print(f"[Evaluation] Processing {bg.get_set_size()} measurements...")
    start_time = time.time()

    for i, measurements_batch in enumerate(bg.next_batch()):
        true_smiles = [m.compound_smiles for m in measurements_batch]
        spectra = [m.spectrum for m in measurements_batch]

        pred_tokenized_smiles = greedy_decoding_run(
            model=model, parameter_dict=parameter_dict, spectra_batch=spectra
        )

        for k in range(len(spectra)):
            pred_smi = clean_detokenized_smiles(
                tokenizer.detokenize(pred_tokenized_smiles[k])
            )

            true_mol = Chem.MolFromSmiles(true_smiles[k])
            pred_mol = Chem.MolFromSmiles(pred_smi)

            if true_mol is None:
                eval_dict["true_smiles"].append(true_smiles[k])
                eval_dict["true_formula"].append("Invalid")
                eval_dict["true_weight"].append(0)
                eval_dict["predicted_smiles"].append(pred_smi)
                eval_dict["predicted_formula"].append("N/A")
                eval_dict["predicted_weight"].append(0)
                eval_dict["is_isomer"].append(False)
                eval_dict["weight_diff"].append(-1)
                eval_dict["tanimoto_similarity"].append(0)
                eval_dict["exact_match"].append(False)
                continue

            true_formula = rdMolDescriptors.CalcMolFormula(true_mol)
            true_weight = round(rdMolDescriptors.CalcExactMolWt(true_mol))
            eval_dict["true_smiles"].append(true_smiles[k])
            eval_dict["true_formula"].append(true_formula)
            eval_dict["true_weight"].append(true_weight)
            eval_dict["predicted_smiles"].append(pred_smi)

            if pred_mol is not None:
                pred_formula = rdMolDescriptors.CalcMolFormula(pred_mol)
                pred_weight = round(rdMolDescriptors.CalcExactMolWt(pred_mol))
                eval_dict["predicted_formula"].append(pred_formula)
                eval_dict["predicted_weight"].append(pred_weight)
                eval_dict["weight_diff"].append(abs(true_weight - pred_weight))
                eval_dict["is_isomer"].append(pred_formula == true_formula)

                true_mol_fp = AllChem.GetMorganFingerprintAsBitVect(true_mol, 2)
                pred_mol_fp = AllChem.GetMorganFingerprintAsBitVect(pred_mol, 2)
                true_canon_smiles = Chem.MolToSmiles(
                    true_mol, canonical=True, isomericSmiles=False
                )
                pred_canon_smiles = Chem.MolToSmiles(
                    pred_mol, canonical=True, isomericSmiles=False
                )
                similarity = DataStructs.FingerprintSimilarity(true_mol_fp, pred_mol_fp)
                eval_dict["tanimoto_similarity"].append(similarity)

                if true_canon_smiles == pred_canon_smiles:
                    eval_dict["exact_match"].append(True)
                    exact_matches += 1
                else:
                    eval_dict["exact_match"].append(False)
            else:
                eval_dict["tanimoto_similarity"].append(0)
                eval_dict["exact_match"].append(False)
                eval_dict["predicted_formula"].append("Invalid")
                eval_dict["predicted_weight"].append(0)
                eval_dict["is_isomer"].append(False)
                eval_dict["weight_diff"].append(-1)

        if (i + 1) % 10 == 0:
            progress = (
                ((i + 1) * parameter_dict["batch_size"]) / bg.get_set_size() * 100
            )
            elapsed = time.time() - start_time
            print(
                f"[Evaluation] Progress: {progress:.1f}% | "
                f"Elapsed: {elapsed / 60:.1f}min"
            )

    total_time = time.time() - start_time
    print(f"[Evaluation] Completed in {total_time / 60:.1f} minutes!")

    eval_df = pd.DataFrame(eval_dict)
    analysis_path = Path.cwd().joinpath(
        "model", parameter_dict["model_name"], "analysis"
    )
    analysis_path.mkdir(parents=True, exist_ok=True)
    eval_df.to_excel(
        analysis_path / f"evaluation_{subset}_{evaluation_dataset}.xlsx", index=False
    )

    validation_set_size = len(eval_df)
    top_1_accuracy = round(100 * exact_matches / validation_set_size, 2)
    valid_smiles_count = (eval_df["predicted_formula"] != "Invalid").sum()
    invalid_smiles_count = (eval_df["predicted_formula"] == "Invalid").sum()
    mean_tanimoto = eval_df["tanimoto_similarity"].mean()

    valid_smiles_pct = 100 * valid_smiles_count / validation_set_size
    invalid_smiles_pct = 100 * invalid_smiles_count / validation_set_size

    with open(
        analysis_path / f"top_1_accuracy_{subset}_{evaluation_dataset}.txt", "w"
    ) as f:
        f.write(f"Top-1 accuracy: {top_1_accuracy}%\n")
        f.write(f"Valid SMILES: {valid_smiles_count} ({valid_smiles_pct:.2f}%)\n")
        f.write(
            f"Invalid SMILES: {invalid_smiles_count} ({invalid_smiles_pct:.2f}%)\n"
        )
        f.write(f"Mean Tanimoto: {mean_tanimoto:.4f}\n")

    if _HAS_MLFLOW:
        mlflow.log_metrics(
            {
                f"{subset}_accuracy": top_1_accuracy,
                f"{subset}_valid_smiles_pct": valid_smiles_pct,
                f"{subset}_mean_tanimoto": mean_tanimoto,
                f"{subset}_evaluation_time_min": total_time / 60,
            }
        )

    print(f"[Evaluation] Top-1 accuracy: {top_1_accuracy}%")
    print(f"[Evaluation] Valid SMILES: {valid_smiles_pct:.2f}%")
    print(f"[Evaluation] Mean Tanimoto: {mean_tanimoto:.4f}")

    if _HAS_MLFLOW and should_end_run:
        mlflow.end_run()


def evaluate_combined_model(
    parameter_dict: ParameterDict,
    model_path_file: Path,
    subset: str,
    real_measurements: List,
    sim_measurements: List,
) -> None:
    """Evaluate a combined model on real and simulated measurements.

    Parameters
    ----------
    parameter_dict:
        Configuration dictionary.
    model_path_file:
        Path to the ``.to`` checkpoint (state dict) to evaluate.
    subset:
        Label for the split being evaluated, e.g. ``"validation"`` or
        ``"test"``. Only used to name output files.
    real_measurements, sim_measurements:
        Pre-loaded measurement lists for each data source. Either may be empty,
        in which case that source is skipped.

    Side Effects
    ------------
    For each non-empty source writes ``evaluation_<subset>_<label>.xlsx`` and
    ``summary_<subset>_<label>.txt`` under ``model/<model_name>/analysis``.
    """
    print(f'\n{"=" * 80}')
    print(f"EVALUATION — {subset.upper()} SET")
    print(f'{"=" * 80}')

    if torch.cuda.is_available():
        device = torch.device(parameter_dict.get("gpu", "cuda:0"))
        torch.cuda.empty_cache()
    else:
        device = torch.device("cpu")

    model = ImprovedTransformer(parameter_dict).to(device)
    _load_state_dict_stripped(model, Path(model_path_file), device)
    model.eval()
    print(f"[Eval] Model loaded from {model_path_file}")

    tokenizer = SmilesTokenizer(parameter_dict)
    analysis_path = Path.cwd() / "model" / parameter_dict["model_name"] / "analysis"
    analysis_path.mkdir(parents=True, exist_ok=True)

    for label, measurements in [
        ("real", real_measurements),
        ("sim", sim_measurements),
    ]:
        if not measurements:
            print(f"[Eval] No {label} {subset} samples — skipping.")
            continue

        print(f"\n[Eval] {label.upper()} {subset}: {len(measurements)} samples...")

        eval_dict = {
            "true_smiles": [],
            "predicted_smiles": [],
            "exact_match": [],
            "true_formula": [],
            "predicted_formula": [],
            "formula_match": [],
            "true_weight": [],
            "predicted_weight": [],
            "weight_diff": [],
            "tanimoto_similarity": [],
        }

        batch_size = parameter_dict["batch_size"]
        with torch.no_grad():
            for start in range(0, len(measurements), batch_size):
                batch = measurements[
                    start : min(start + batch_size, len(measurements))
                ]
                true_smiles = [m.compound_smiles for m in batch]
                spectra = [m.spectrum for m in batch]

                pred_tokens = greedy_decoding_run(model, parameter_dict, spectra)

                for k in range(len(spectra)):
                    pred_smi = clean_detokenized_smiles(
                        tokenizer.detokenize(pred_tokens[k])
                    )
                    true_smi = true_smiles[k]

                    true_mol = Chem.MolFromSmiles(true_smi)
                    pred_mol = Chem.MolFromSmiles(pred_smi)

                    eval_dict["true_smiles"].append(true_smi)
                    eval_dict["predicted_smiles"].append(pred_smi)

                    if true_mol is None:
                        eval_dict["true_formula"].append("Invalid")
                        eval_dict["predicted_formula"].append("N/A")
                        eval_dict["formula_match"].append(False)
                        eval_dict["true_weight"].append(0)
                        eval_dict["predicted_weight"].append(0)
                        eval_dict["weight_diff"].append(-1)
                        eval_dict["tanimoto_similarity"].append(0)
                        eval_dict["exact_match"].append(False)
                        continue

                    true_formula = rdMolDescriptors.CalcMolFormula(true_mol)
                    true_weight = round(rdMolDescriptors.CalcExactMolWt(true_mol))
                    eval_dict["true_formula"].append(true_formula)
                    eval_dict["true_weight"].append(true_weight)

                    if pred_mol is not None:
                        pred_formula = rdMolDescriptors.CalcMolFormula(pred_mol)
                        pred_weight = round(rdMolDescriptors.CalcExactMolWt(pred_mol))
                        eval_dict["predicted_formula"].append(pred_formula)
                        eval_dict["predicted_weight"].append(pred_weight)
                        eval_dict["weight_diff"].append(abs(true_weight - pred_weight))
                        eval_dict["formula_match"].append(true_formula == pred_formula)

                        true_canon = Chem.MolToSmiles(
                            true_mol, canonical=True, isomericSmiles=False
                        )
                        pred_canon = Chem.MolToSmiles(
                            pred_mol, canonical=True, isomericSmiles=False
                        )
                        eval_dict["exact_match"].append(true_canon == pred_canon)

                        try:
                            fp_t = AllChem.GetMorganFingerprintAsBitVect(true_mol, 2)
                            fp_p = AllChem.GetMorganFingerprintAsBitVect(pred_mol, 2)
                            eval_dict["tanimoto_similarity"].append(
                                DataStructs.FingerprintSimilarity(fp_t, fp_p)
                            )
                        except Exception:
                            eval_dict["tanimoto_similarity"].append(0)
                    else:
                        eval_dict["predicted_formula"].append("Invalid")
                        eval_dict["predicted_weight"].append(0)
                        eval_dict["weight_diff"].append(-1)
                        eval_dict["formula_match"].append(False)
                        eval_dict["tanimoto_similarity"].append(0)
                        eval_dict["exact_match"].append(False)

        eval_df = pd.DataFrame(eval_dict)
        eval_df.to_excel(
            analysis_path / f"evaluation_{subset}_{label}.xlsx", index=False
        )

        total = len(eval_df)
        exact = eval_df["exact_match"].sum()
        formula = eval_df["formula_match"].sum()
        valid = (eval_df["predicted_formula"] != "Invalid").sum()
        mean_tani = eval_df["tanimoto_similarity"].mean()

        summary = (
            f"{label.upper()} {subset} results:\n"
            f"  Samples:       {total}\n"
            f"  Top-1 Acc:     {100 * exact / total:.2f}%\n"
            f"  Formula Match: {100 * formula / total:.2f}%\n"
            f"  Valid SMILES:  {100 * valid / total:.2f}%\n"
            f"  Mean Tanimoto: {mean_tani:.4f}\n"
        )
        print(summary)

        with open(analysis_path / f"summary_{subset}_{label}.txt", "w") as f:
            f.write(summary)
