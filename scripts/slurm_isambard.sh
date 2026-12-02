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
#   # Fast smoke run using cached Qwen3-1.7B:
#   PRESET=smoke MODEL=Qwen/Qwen3-1.7B sbatch -A <project-account> scripts/slurm_isambard.sh
#
#   # Full GH200 run (Avalon-M1 time_cap curriculum):
#   PRESET=gh200 MODEL=Qwen/Qwen3-1.7B sbatch -A <project-account> scripts/slurm_isambard.sh
#
#   # Latency-pressure ablation:
#   PRESET=gh200 MODEL=Qwen/Qwen3-1.7B REWARD_MODE=no_pressure sbatch -A <project-account> scripts/slurm_isambard.sh

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p logs

# Derive Brics project dir from $HOME (e.g. /home/u6xe/louisk.u6xe -> u6xe),
# since SLURM_JOB_ACCOUNT may have a "brics." prefix (e.g. brics.u6xe).
PROJECT_DIR="${PROJECT_DIR:-$(basename "$(dirname "${HOME}")")}"
SCRATCH_ROOT="${SCRATCH_DIR:-/scratch/${PROJECT_DIR}/${USER}}"
export HF_HOME="${HF_HOME:-${SCRATCH_ROOT}/hf_cache}"
mkdir -p "${HF_HOME}"

# Pick ARM64 virtualenv (override via VENV=/path/to/venv)
if [ -n "${VENV:-}" ] && [ -f "${VENV}/bin/activate" ]; then
    source "${VENV}/bin/activate"
elif [ -f ".venv/bin/activate" ]; then
    VENV="$(pwd)/.venv"
    source "${VENV}/bin/activate"
elif [ -f "${HOME}/venv-agrpo/bin/activate" ]; then
    VENV="${HOME}/venv-agrpo"
    source "${VENV}/bin/activate"
elif [ -f "${HOME}/venv/bin/activate" ]; then
    VENV="${HOME}/venv"
    source "${VENV}/bin/activate"
fi

# CUDA forward-compat guard for Isambard-AI GH200 nodes with driver < 580 + CUDA 13 wheels
CUDA_COMPAT_DIR="${CUDA_COMPAT_DIR:-${SCRATCH_ROOT}/cuda-compat/usr/local/cuda-13.0/compat}"
DRIVER_MAJOR="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 | cut -d. -f1 || true)"
if [ -d "${CUDA_COMPAT_DIR}" ] && [ -n "${DRIVER_MAJOR}" ] && [ "${DRIVER_MAJOR}" -lt 580 ]; then
    export LD_LIBRARY_PATH="${CUDA_COMPAT_DIR}:${LD_LIBRARY_PATH:-}"
fi

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

PRESET="${PRESET:-gh200}"
REWARD_MODE="${REWARD_MODE:-time_cap}"
MODEL="${MODEL:-}"
RUN_TAG="${PRESET}_${REWARD_MODE}_job${SLURM_JOB_ID:-local}"
OUT_DIR="${OUT_DIR:-${SCRATCH_ROOT}/nano-rlcr-runs/${RUN_TAG}}"

echo "Host: $(hostname) | Arch: $(uname -m) | Job: ${SLURM_JOB_ID:-local} | Driver: ${DRIVER_MAJOR:-unknown}"
echo "Preset: ${PRESET} | Reward: ${REWARD_MODE} | Model: ${MODEL:-preset-default} | Output: ${OUT_DIR}"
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
