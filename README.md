<!-- markdownlint-disable MD033 MD041 -->
<div align="center">

# gcms-transformer

**A Transformer for GC–EI–MS → SMILES structure elucidation**

Predict molecular structures (SMILES) directly from gas-chromatography
electron-ionization mass spectra.

[![Python](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Code style: ruff](https://img.shields.io/badge/lint-ruff-orange.svg)](https://github.com/astral-sh/ruff)

📖 **Project website:** https://YOUR-GITHUB-USERNAME.github.io/gcms-transformer/

</div>

---

## Overview

`gcms-transformer` is a sequence-to-sequence Transformer that maps a
**GC–EI–MS spectrum** (a vector of *m/z* → intensity peaks) to a **SMILES
string** describing the molecule that produced it. It is designed for
de-novo structure elucidation of unknown compounds from their electron
ionization fragmentation patterns.

The model treats the problem as translation: the encoder reads the spectrum
(peaks embedded with their *m/z* position and intensity), and the decoder
autoregressively generates SMILES tokens. It supports **combined training on
simulated and real-world spectra**, with SMILES augmentation applied to the
scarce real data only, plus greedy, top-k, and beam-search decoding for
inference.

### Key features

- **Spectrum-aware encoder** — peaks are embedded with sinusoidal *m/z*
  positional encoding and an intensity-gated embedding, with an optional
  *peak-relationship encoder* that models neutral-loss / fragment
  relationships between peaks.
- **Two training workflows** — a simulated-only baseline and the main
  combined (simulated + real) fine-tuning workflow.
- **Real-only SMILES augmentation** — randomized (non-canonical) SMILES are
  generated for real samples to combat overfitting on the small real set,
  while simulated data is left untouched.
- **Robust decoding** — greedy, top-k sampling, and batched beam search with
  length-penalty normalization.
- **Top-k accuracy evaluation** — exports per-sample predictions and
  aggregate top-1/top-k accuracy to Excel.
- **Production niceties** — mixed-precision (fp16/bf16), gradient clipping,
  warmup + cosine LR schedule, early stopping on real-validation accuracy,
  automatic checkpoint pruning, and optional MLflow tracking.

---

## Installation

Requires **Python 3.9+**. A CUDA-capable GPU is strongly recommended for
training.

```bash
git clone https://github.com/YOUR-GITHUB-USERNAME/gcms-transformer.git
cd gcms-transformer

# Editable install (recommended for development)
pip install -e .

# ...or with the optional extras
pip install -e ".[tracking,hjson,dev]"
```

Core dependencies (installed automatically): `torch`, `numpy`, `pandas`,
`rdkit`, `deepchem`, `openpyxl`, `tqdm`. Optional extras:

| Extra      | Adds        | Enables                                   |
|------------|-------------|-------------------------------------------|
| `tracking` | `mlflow`    | Experiment tracking of metrics/params     |
| `hjson`    | `hjson`     | Human-friendly (commented) config parsing |
| `dev`      | ruff, mypy… | Linting, type-checking, tests             |

> RDKit and DeepChem are easiest to install via `conda`/`mamba` if `pip`
> gives you trouble on your platform.

---

## Data format

Each dataset is a single CSV file with the following columns:

| Column     | Required | Description                                                        |
|------------|----------|--------------------------------------------------------------------|
| `SMILES`   | ✅       | Target structure as a SMILES string.                               |
| `SPECTRUM` | ✅       | The EI mass spectrum as a Python-dict-literal string (see below).  |
| `NAME`     | ⬜       | Optional compound identifier; auto-generated if absent.            |

The `SPECTRUM` cell is a `{m/z: intensity, ...}` dictionary literal, e.g.:

```text
"{41: 999, 43: 500, 57: 320, 71: 155, 91: 88}"
```

On ingestion each spectrum is projected onto a dense vector of length
`max_mz` (default **1000**), **max-normalized** so the base peak = `1.0`,
rounded to 5 decimals, and thresholded (peaks below `0.005` are dropped).

The combined workflow expects **two** such CSVs — a large *simulated* set and
a smaller *real-world* set — configured via `sim_csv_path` and
`real_csv_path` in the config.

---

## Quickstart

The project ships **two console scripts** (after `pip install -e .`) and two
equivalent top-level launchers you can run from a source checkout without
installing:

| Workflow        | Console script         | Source-checkout launcher   |
|-----------------|------------------------|----------------------------|
| Combined (main) | `gcms-train-combined`  | `python train_combined.py` |
| Simulated-only  | `gcms-run`             | `python run.py`            |

### 1. Prepare and split the data (run once)

```bash
gcms-train-combined --config configs/config_combined.json \
    --prepare-data-only --make-split
```

This ingests both CSVs into chunked pickle datasets, creates leak-checked
80/10/10 train/validation/test splits, and exports clean CSV copies.

### 2. Train (simulated + real combined)

```bash
gcms-train-combined --config configs/config_combined.json \
    --train \
    --precision fp16 \
    --smiles-aug 5 \
    --sim-train-samples 1000000 \
    --real-train-samples 0 \
    --sim-val-samples 1000 --sim-test-samples 1000 \
    --real-val-samples 1000 --real-test-samples 1000 \
    --val-interval 2 --epochs 50 --patience 20 \
    --eval-test
```

SMILES augmentation (here `5×`) is applied to **real** samples only.
`--real-train-samples 0` means "use all real training samples".

### 3. Beam-search evaluation of a trained model

```bash
gcms-train-combined --config configs/config_combined.json \
    --eval-beam --eval-test --beam-width 10 --beam-batch-size 256
```

> The `scripts/` directory contains ready-to-submit SLURM batch scripts
> (`slurm_train_combined.sh`, `slurm_beam_eval.sh`) that wrap exactly these
> commands for a multi-GPU cluster.

---

## Command-line reference (combined workflow)

Any flag overrides the corresponding key in the JSON config.

| Flag                       | Meaning                                               |
|----------------------------|-------------------------------------------------------|
| `--config, -c`             | Path to the JSON config (**required**).               |
| `--prepare-data-only`      | Ingest/split data, then stop.                         |
| `--make-split`             | (Re)create splits and run the leakage check.          |
| `--train`                  | Train from scratch on combined data.                  |
| `--eval-val` / `--eval-test` | Greedy evaluation on validation / test sets.        |
| `--eval-beam`              | Beam-search evaluation.                               |
| `--precision`              | `fp32` / `fp16` / `bf16` / `auto`.                    |
| `--smiles-aug N`           | Real-only augmentation multiplier.                    |
| `--epochs`, `--patience`, `--val-interval` | Training-loop controls.               |
| `--batch-size`, `--lr`, `--warmup-epochs`, `--weight-decay`, `--grad-clip`, `--label-smoothing` | Optimizer/schedule overrides. |
| `--sim-*-samples` / `--real-*-samples` | Per-split sample caps (`0` = all).        |
| `--beam-width`, `--beam-batch-size`, `--beam-subset` | Beam-search controls.       |
| `--use-best`               | Evaluate the best checkpoint instead of the last.     |
| `--mlflow-experiment`      | MLflow experiment name (if MLflow installed).         |

Run `gcms-train-combined --help` (or `gcms-run --help`) for the full list.

---

## Configuration

Training is driven by a JSON config; see
[`configs/config_combined.json`](configs/config_combined.json). Selected keys:

| Key                          | Meaning                                             |
|------------------------------|-----------------------------------------------------|
| `model_name`                 | Output directory name under `model/`.               |
| `sim_dataset` / `real_dataset` | Dataset identifiers (used for on-disk paths).     |
| `sim_csv_path` / `real_csv_path` | Source CSV files.                               |
| `d_model`, `dim_ff`, `n_heads` | Transformer width / FFN size / attention heads.   |
| `n_encoder_layer` / `n_decoder_layer` | Layer counts (**see note below**).          |
| `dropout`                    | Dropout probability.                                |
| `use_peak_relationship_encoder` | Toggle the peak-relationship encoder.            |
| `src_vocab_size`, `src_max_length`, `tgt_max_length` | Sequence limits.            |
| `tgt_padding_token_index` (0), `tgt_start_token_index` (3), `tgt_end_token_index` (4) | Special-token IDs (must match `vocab.txt`). |
| `finetune_epochs`, `batch_size`, `finetune_learning_rate` | Core training knobs.   |
| `warmup_epochs`, `eta_min`, `weight_decay`, `label_smoothing`, `grad_clip` | Schedule/regularization. |
| `smiles_augmentation`        | Real-only augmentation multiplier.                  |
| `early_stopping_patience`    | Patience (epochs) on real-val accuracy.             |
| `keep_last_n_checkpoints`    | Keep only the N most recent epoch checkpoints.      |
| `validation_interval`        | Validate every N epochs.                            |
| `beam_width`, `beam_length_penalty_alpha`, `beam_max_top_k` | Beam-search settings. |

---

## Architecture notes

A few deliberate design details are worth calling out for reproducibility:

- **Fixed stack depth.** The core model builds its encoder, decoder, and
  peak-relationship stacks with a **fixed depth of 8 layers**, regardless of
  the `n_encoder_layer` / `n_decoder_layer` values in the config. This
  matches the architecture the released checkpoints were trained with; the
  config keys are retained for documentation but do not change the built
  network. If you retrain from scratch and want a different depth, change the
  `_FIXED_STACK_DEPTH` constant in `models/transformer.py`.
- **Special tokens.** The decoder uses `[CLS]` (id `3`) as the start token
  and `[SEP]` (id `4`) as the end token, with `[PAD]` = `0`. These must stay
  consistent with `data/vocab.txt`.
- **Vocabulary.** SMILES are tokenized with a WordPiece-style vocabulary
  (`data/vocab.txt`) via a DeepChem tokenizer.
- **Two workflows, two configs.** The *combined* workflow uses the keys shown
  above (`finetune_epochs`, `sim_*`/`real_*`, …). The *simulated-only*
  baseline (`gcms-run`) instead reads legacy keys such as `train_dataset`,
  `epochs`, `learning_rate`, `learning_rate_scheduler`, `validation_dataset`,
  and `test_dataset`.

---

## Outputs

Training and evaluation write to the working directory:

- `model/<model_name>/` — checkpoints (`epochs/`), the best/last model
  weights, and analysis artifacts.
- `training_history.csv` — per-epoch loss/accuracy history.
- `evaluation_<subset>_<label>.xlsx` — per-sample predictions with
  top-1/top-k accuracy.
- MLflow runs under `mlruns/` (if MLflow is installed).

---

## Repository structure

```text
gcms-transformer/
├── README.md
├── LICENSE                     MIT
├── pyproject.toml              Packaging + console scripts + tooling config
├── requirements.txt
├── CITATION.cff
├── run.py                      Launcher: simulated-only workflow
├── train_combined.py           Launcher: combined workflow
├── configs/
│   └── config_combined.json    Combined-training hyperparameters
├── data/
│   └── vocab.txt               SMILES tokenizer vocabulary
├── scripts/
│   ├── slurm_train_combined.sh SLURM: prepare + train
│   └── slurm_beam_eval.sh      SLURM: beam-search evaluation
├── docs/
│   └── index.html              GitHub Pages project website
└── src/gcms_transformer/
    ├── __init__.py             Public API (lazy-loaded)
    ├── config.py               Constants + config loading
    ├── cli.py                  combined_main / simulated_main
    ├── data/                   Structures, ingest, tokenizer, splits, batching, augmentation, loaders
    ├── models/                 Losses, positional encoding, embeddings, peak encoder, Transformer
    ├── inference/              Greedy, top-k, and beam-search decoding
    ├── evaluation/             Metrics + evaluators (greedy & combined)
    ├── training/               Schedulers, early stopping, trainers
    └── utils/                  Performance (AMP) + memory helpers
```

---

## Using the package as a library

```python
import gcms_transformer as gt

# Load a config and prepare data
params = gt.load_config("configs/config_combined.json")

# Run the combined training workflow programmatically
gt.train_combined(params)

# Inference helpers, tokenizer, and the model class are all exported:
tokenizer = gt.SmilesTokenizer("data/vocab.txt")
model = gt.ImprovedTransformer(...)
```

The top-level package lazily exposes the full public API — see
`src/gcms_transformer/__init__.py` for the complete list.

---

## Website

A single-page project site is included at
[`docs/index.html`](docs/index.html). To publish it with **GitHub Pages**:

1. Push the repository to GitHub.
2. Go to **Settings → Pages**.
3. Under *Build and deployment*, set **Source = Deploy from a branch**,
   **Branch = `main`**, **Folder = `/docs`**, then save.
4. Your site goes live at
   `https://YOUR-GITHUB-USERNAME.github.io/gcms-transformer/`.

Remember to replace `YOUR-GITHUB-USERNAME` in this README and in
`docs/index.html` with your actual GitHub handle.

---

## Citation

If you use this software in your research, please cite it (see
[`CITATION.cff`](CITATION.cff)):

```bibtex
@software{gcms_transformer,
  title  = {gcms-transformer: A Transformer for GC-EI-MS to SMILES structure elucidation},
  author = {The gcms-transformer authors},
  year   = {2026},
  url    = {https://github.com/YOUR-GITHUB-USERNAME/gcms-transformer},
  version = {1.0.0}
}
```

## License

Released under the [MIT License](LICENSE).
