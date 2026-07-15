#!/bin/bash
#SBATCH --job-name=GCMS_COMB
#SBATCH --output=GCMS_COMB_%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --partition=GPU
#SBATCH --gres=gpu:a40:4
#SBATCH --mem=150G

set -eo pipefail
echo "Working dir: $PWD"
source ~/spp_ahq/bin/activate || { echo "Env failed"; exit 1; }
export PYTHONUNBUFFERED=1

# ===== Step 1: Data preparation (run once) =====
# Prepares and splits BOTH simulated and real datasets
python train_combined_gcms_transformer.py \
  --config config_combined.json \
  --prepare-data-only \
  --make-split 2>&1 | tee -a output_combined.txt

# ===== Step 2: Training =====
# Train on BOTH sim + real combined
# SMILES augmentation (5x) applied ONLY to real data
python train_combined_gcms_transformer.py \
  --config config_combined.json \
  --train \
  --precision fp16 \
  --smiles-aug 5 \
  --sim-train-samples 1000000 \
  --real-train-samples 0 \
  --sim-val-samples 1000 \
  --sim-test-samples 1000 \
  --real-val-samples 1000 \
  --real-test-samples 1000 \
  --val-interval 2 \
  --epochs 50 \
  --patience 20 \
  --eval-test 2>&1 | tee -a output_combined1.txt

echo "Done. Results in: $PWD"
