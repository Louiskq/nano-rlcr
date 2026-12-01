#!/bin/bash
#SBATCH --job-name=nano-rlcr
#SBATCH --partition=workq
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# Parameterized Slurm batch script for Isambard-AI (NVIDIA GH200, 96 GB HBM3).
# Submit with your Brics project account:
#   sbatch -A <project-account> scripts/slurm_isambard.sh

set -euo pipefail

mkdir -p logs

module purge
module load brics/default
module load cuda

# Route Hugging Face cache to fast scratch storage instead of home quota.
ACCOUNT="${SLURM_JOB_ACCOUNT:-<account>}"
SCRATCH_ROOT="/scratch/${ACCOUNT}/${USER}"
export HF_HOME="${HF_HOME:-${SCRATCH_ROOT}/hf_cache}"
mkdir -p "${HF_HOME}"

# Activate project venv (create on an Isambard ARM64 node — do not copy x86/macOS venvs).
if [ -f ".venv/bin/activate" ]; then
    source .venv/bin/activate
elif [ -f "${HOME}/venv/bin/activate" ]; then
    source "${HOME}/venv/bin/activate"
fi

echo "Host: $(hostname) | Arch: $(uname -m) | Job: ${SLURM_JOB_ID:-local}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

# Phase 1 verification (Phase 2 replaces this with: python -m nano_rlcr.train.rlcr ...)
srun python scripts/run_baselines.py --episodes 64 --out-dir "logs/run_${SLURM_JOB_ID:-local}"
