#!/bin/bash
#SBATCH --job-name=agentic-opd
#SBATCH --partition=short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --output=logs/opd_%j.out
#SBATCH --error=logs/opd_%j.err
set -euo pipefail
: "${PYTHON_BIN:?Set PYTHON_BIN to your prepared Python environment}"
: "${STUDENT_PATH:?Set STUDENT_PATH to a cached compatible model snapshot}"
: "${TEACHER_PATH:?Set TEACHER_PATH to a cached compatible model snapshot}"
: "${DATA_DIR:?Set DATA_DIR to the official GSM8K JSONL directory}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
cat "$STUDENT_PATH"/*.safetensors "$TEACHER_PATH"/*.safetensors > /dev/null
"$PYTHON_BIN" -u train_opd_htc.py --student "$STUDENT_PATH" --teacher "$TEACHER_PATH" \
 --data "$DATA_DIR" --output "run_$SLURM_JOB_ID" --steps 4 --max-tokens 256
