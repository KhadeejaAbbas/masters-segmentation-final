#!/bin/bash
#SBATCH --job-name=seg-infer
#SBATCH --output=logs/infer_%j.out
#SBATCH --error=logs/infer_%j.err
#SBATCH --time=02:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G

set -euxo pipefail

cd "$SLURM_SUBMIT_DIR"

echo "Job started: $(date)"
echo "Working directory: $PWD"

VENV_DIR="${BENCH_VENV:-../.venv}"

# Check virtual environment
if [[ ! -f "$VENV_DIR/bin/activate" ]]; then
    echo "ERROR: Virtual environment not found at $VENV_DIR"
    exit 1
fi

source "$VENV_DIR/bin/activate"

echo "Python: $(which python)"
python --version

# Check PyTorch and CUDA
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available())"

nvidia-smi

python -u run_inference.py "$@"
