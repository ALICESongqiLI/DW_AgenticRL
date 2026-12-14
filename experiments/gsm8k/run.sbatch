#!/bin/bash
#SBATCH --job-name=agentic-gsm8k
#SBATCH --partition=short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/gsm8k_%j.out
#SBATCH --error=logs/gsm8k_%j.err
set -euo pipefail
: "${PYTHON_BIN:?Set PYTHON_BIN to your Python executable}"
: "${MODEL_PATH:?Set MODEL_PATH to your local model snapshot}"
mkdir -p logs
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
"$PYTHON_BIN" -u train_gsm8k_htc.py --output "run_$SLURM_JOB_ID" \
    --steps 4 --batch-size 2 --group-size 4 --max-tokens 512 --eval-size 4
