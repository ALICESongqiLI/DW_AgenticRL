#!/bin/bash
#SBATCH --job-name=agentic-task01
#SBATCH --partition=short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=00:15:00
#SBATCH --output=logs/task01_%j.out
#SBATCH --error=logs/task01_%j.err
set -euo pipefail
: "${PYTHON_BIN:?Set PYTHON_BIN to your Python executable}"
: "${MODEL_PATH:?Set MODEL_PATH to your local model snapshot}"
mkdir -p logs
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
"$PYTHON_BIN" -u train_htc_minimal.py --output "run_$SLURM_JOB_ID"
