#!/bin/bash
# One-time environment setup on an Isambard-AI (ARM64 / GH200) login or compute node.
# Never copy a macOS or x86_64 venv onto Isambard — GH200 is aarch64.

set -euo pipefail

module purge
module load brics/default
module load cuda

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[train,dev]"

echo "Verifying installation..."
python -c "import torch, transformers, peft; print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available(), 'transformers:', transformers.__version__, 'peft:', peft.__version__)"
pytest -v
