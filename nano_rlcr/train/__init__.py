"""Phase 2: PyTorch + LoRA RLCR trainer for LLM agent swarms."""

from nano_rlcr.train.config import RLCRConfig
from nano_rlcr.train.trajectory import (
    TokenizedTrajectory,
    extract_rollout_trajectories,
    tokenize_agent_conversation,
)

__all__ = [
    "RLCRConfig",
    "TokenizedTrajectory",
    "extract_rollout_trajectories",
    "tokenize_agent_conversation",
]
