#!/bin/bash
#SBATCH --job-name=GCMS_COMB
#SBATCH --output=GCMS_COMB_%j.out
#SBATCH --partition=GPU
#SBATCH --gres=gpu:3090:1
#SBATCH --mem=50G

set -eo pipefail
echo "Working dir: $PWD"
source ~/spp_ahq/bin/activate || { echo "Env failed"; exit 1; }
export PYTHONUNBUFFERED=1


python train_combined_gcms_transformer.py --config config_combined.json --eval-beam --eval-test --beam-width 10 --beam-batch-size 256 2>&1 | tee -a output_combined_test_beam.txt

echo "Done. Results in: $PWD"