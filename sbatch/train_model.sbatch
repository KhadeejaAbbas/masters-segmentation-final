#!/bin/bash
#SBATCH --job-name=seg-train
#SBATCH --output=logs/train_%j.out
#SBATCH --error=logs/train_%j.err
#SBATCH --time=24:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source "${BENCH_VENV:-../.venv}/bin/activate"

export nnUNet_compile=False

python -u run_training.py "$@"
