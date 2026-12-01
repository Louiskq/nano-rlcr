#!/bin/bash
#SBATCH --job-name=nano-rlcr
#SBATCH --partition=workq
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# Parameterized Slurm batch script for Isambard-AI (NVIDIA GH200, 96 GB HBM3).
#
# Examples:
#   # Fast 1.5B smoke run:
#   PRESET=smoke sbatch -A <project-account> scripts/slurm_isambard.sh
#
#   # Full 3B GH200 run (Avalon-M1 time_cap curriculum):
#   PRESET=gh200 sbatch -A <project-account> scripts/slurm_isambard.sh
#
#   # Latency-pressure ablation:
#   PRESET=gh200 REWARD_MODE=no_pressure sbatch -A <project-account> scripts/slurm_isambard.sh

set -euo pipefail

mkdir -p logs

module purge
module load brics/default
module load cuda

# Route Hugging Face cache & outputs to fast scratch storage instead of home quota.
ACCOUNT="${SLURM_JOB_ACCOUNT:-<account>}"
SCRATCH_ROOT="/scratch/${ACCOUNT}/${USER}"
export HF_HOME="${HF_HOME:-${SCRATCH_ROOT}/hf_cache}"
mkdir -p "${HF_HOME}"

# Activate ARM64 venv (built on Isambard via scripts/setup_isambard.sh).
if [ -f ".venv/bin/activate" ]; then
    source .venv/bin/activate
elif [ -f "${HOME}/venv/bin/activate" ]; then
    source "${HOME}/venv/bin/activate"
fi

PRESET="${PRESET:-gh200}"
REWARD_MODE="${REWARD_MODE:-time_cap}"
MODEL="${MODEL:-}"
RUN_TAG="${PRESET}_${REWARD_MODE}_job${SLURM_JOB_ID:-local}"
OUT_DIR="${OUT_DIR:-${SCRATCH_ROOT}/nano-rlcr-runs/${RUN_TAG}}"

echo "Host: $(hostname) | Arch: $(uname -m) | Job: ${SLURM_JOB_ID:-local}"
echo "Preset: ${PRESET} | Reward: ${REWARD_MODE} | Output: ${OUT_DIR}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

EXTRA_ARGS=()
if [ -n "${MODEL}" ]; then
    EXTRA_ARGS+=(--model "${MODEL}")
fi

srun python scripts/train_rlcr.py \
    --preset "${PRESET}" \
    --reward-mode "${REWARD_MODE}" \
    --output-dir "${OUT_DIR}" \
    "${EXTRA_ARGS[@]}"
