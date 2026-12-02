"""Configuration dataclass for Phase 2 RLCR swarm training."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from nano_rlcr.env import GraphConfig, LatencyConfig, RewardConfig


@dataclass
class RLCRConfig:
    """All hyperparameters for RLCR training on Isambard-AI (GH200) or single GPU."""

    # Model & LoRA
    model_name: str = "Qwen/Qwen2.5-3B-Instruct"
    dtype: str = "bfloat16"  # "bfloat16" | "float16" | "float32"
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: List[str] = field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )
    gradient_checkpointing: bool = True

    # Environment & Swarm topology
    topology: str = "peers"  # "peers" | "ceo"
    num_agents: int = 3
    num_targets: int = 6
    hops: int = 3
    num_shards: int = 18
    coupling: float = 1.0
    distractors_per_shard: int = 2
    communication_enabled: bool = True

    # Logical-clock latency & Avalon-M1 increasing T_max curriculum
    t_max_start: float = 75.0
    t_max_end: float = 105.0
    tokens_per_sec: float = 50.0
    read_shard_sec: float = 6.0
    max_turns_per_agent: int = 24
    max_tools_per_turn: int = 2

    # RLCR algorithm (GRPO / flat collective advantage)
    reward_mode: str = "time_cap"  # "time_cap" | "latency_penalty" | "no_pressure"
    latency_beta: float = 0.25
    normalize_std: bool = True
    tasks_per_step: int = 4
    group_size: int = 6
    total_steps: int = 200
    ppo_epochs: int = 2
    clip_eps: float = 0.2
    kl_coef: float = 0.02
    lr: float = 5e-5
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    micro_batch_size: int = 4
    max_seq_len: int = 3072

    # Optional cold-start SFT warmup (teaches valid XML tool syntax & breaks
    # small-model symmetry collapse; post-SFT weights are anchored as KL ref).
    # "mixed" = 70% unorganized + 30% coordinated so RLCR still does the heavy lifting.
    sft_warmup_steps: int = 0
    sft_episodes: int = 24
    sft_source: str = "mixed"  # "mixed" | "unorganized" | "coordinated" | "ceo"
    sft_lr: float = 3e-5

    # Rollout generation
    gen_batch_size: int = 32
    max_new_tokens: int = 72
    temperature: float = 0.8
    top_p: float = 0.95
    eval_temperature: float = 0.2
    enable_thinking: bool = False

    # Evaluation, Village Problem test & logging
    seed: int = 42
    eval_every: int = 20
    eval_episodes: int = 16
    eval_seed_offset: int = 100_000
    village_eval_agents: int = 6  # Zero-shot scaling eval (train N=3 -> eval N=6)
    save_every: int = 50
    output_dir: str = "runs/rlcr_default"
    wandb_project: Optional[str] = None
    wandb_run_name: Optional[str] = None

    def t_max_at_step(self, step: int) -> float:
        """Linearly ramp T_max from t_max_start to t_max_end over total_steps."""
        if self.total_steps <= 1:
            return self.t_max_end
        frac = max(0.0, min(1.0, step / float(self.total_steps - 1)))
        return self.t_max_start + frac * (self.t_max_end - self.t_max_start)

    def graph_config(self) -> GraphConfig:
        return GraphConfig(
            num_targets=self.num_targets,
            hops=self.hops,
            num_shards=self.num_shards,
            coupling=self.coupling,
            distractors_per_shard=self.distractors_per_shard,
        )

    def latency_config(
        self, step: Optional[int] = None, *, for_eval: bool = False
    ) -> LatencyConfig:
        t_max = self.t_max_end if (step is None or for_eval) else self.t_max_at_step(step)
        if not for_eval and self.reward_mode == "no_pressure":
            t_max = max(t_max, 180.0)
        return LatencyConfig(
            t_max=t_max,
            tokens_per_sec=self.tokens_per_sec,
            read_shard_sec=self.read_shard_sec,
            max_turns_per_agent=self.max_turns_per_agent,
            max_tools_per_turn=self.max_tools_per_turn,
        )

    def reward_config(self) -> RewardConfig:
        return RewardConfig(
            mode=self.reward_mode,
            latency_beta=self.latency_beta,
            normalize_std=self.normalize_std,
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load_json(cls, path: Path) -> "RLCRConfig":
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(**data)
