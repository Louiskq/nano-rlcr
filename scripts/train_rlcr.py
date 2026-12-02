#!/usr/bin/env python3
"""CLI entrypoint for Phase 2 RLCR swarm training on GPU (e.g. Isambard-AI GH200).

Examples:
    # Fast smoke run on 1 GPU with Qwen2.5-1.5B-Instruct
    python scripts/train_rlcr.py --preset smoke

    # Full Isambard-AI GH200 training run (Qwen2.5-3B-Instruct, N=3, Village eval N=6)
    python scripts/train_rlcr.py --preset gh200 --output-dir runs/gh200_time_cap

    # Ablation: explicit latency penalty vs. no latency pressure
    python scripts/train_rlcr.py --preset gh200 --reward-mode latency_penalty --output-dir runs/gh200_lat_pen
    python scripts/train_rlcr.py --preset gh200 --reward-mode no_pressure --output-dir runs/gh200_no_pressure
"""

from __future__ import annotations

import argparse
from typing import Dict

from nano_rlcr.train.config import RLCRConfig
from nano_rlcr.train.rlcr import RLCRTrainer


_PRESETS: Dict[str, Dict[str, object]] = {
    "smoke": {
        "model_name": "Qwen/Qwen2.5-1.5B-Instruct",
        "gradient_checkpointing": False,
        "num_agents": 2,
        "num_targets": 4,
        "hops": 2,
        "num_shards": 10,
        "t_max_start": 60.0,
        "t_max_end": 70.0,
        "tasks_per_step": 2,
        "group_size": 4,
        "total_steps": 10,
        "sft_warmup_steps": 0,
        "eval_every": 5,
        "eval_episodes": 4,
        "village_eval_agents": 4,
        "save_every": 10,
        "gen_batch_size": 32,
        "micro_batch_size": 4,
    },
    "gh200": {
        "model_name": "Qwen/Qwen3-1.7B",
        "dtype": "bfloat16",
        "gradient_checkpointing": True,
        "num_agents": 3,
        "num_targets": 6,
        "hops": 2,
        "num_shards": 10,
        "t_max_start": 75.0,
        "t_max_end": 55.0,
        "max_turns_per_agent": 16,
        "tasks_per_step": 4,
        "group_size": 8,
        "total_steps": 80,
        "ppo_epochs": 2,
        "lr": 2e-5,
        "kl_coef": 0.01,
        "latency_beta": 0.35,
        "temperature": 1.0,
        "sft_warmup_steps": 0,
        "eval_every": 20,
        "eval_episodes": 12,
        "village_eval_agents": 6,
        "save_every": 40,
        "gen_batch_size": 64,
        "micro_batch_size": 4,
    },
    "phase3": {
        "model_name": "Qwen/Qwen3-1.7B",
        "dtype": "bfloat16",
        "gradient_checkpointing": True,
        "topology": "peers",
        "num_agents": 3,
        "num_targets": 6,
        "hops": 2,
        "num_shards": 10,
        # Avalon-M1 increasing T_max curriculum (avoids zero-variance cliff)
        "t_max_start": 45.0,
        "t_max_end": 60.0,
        "max_turns_per_agent": 14,
        "tasks_per_step": 4,
        "group_size": 8,
        "total_steps": 60,
        "ppo_epochs": 2,
        "lr": 2e-5,
        "kl_coef": 0.02,
        "latency_beta": 0.35,
        "temperature": 0.9,
        # Gentle 1-epoch mixed diversity warmup (70% unorganized / 30% coordinated)
        # + post-SFT reference anchoring so RLCR starts at KL = 0.
        "sft_warmup_steps": 12,
        "sft_episodes": 48,
        "sft_source": "mixed",
        "sft_lr": 3e-5,
        "eval_every": 15,
        "eval_episodes": 12,
        "village_eval_agents": 6,
        "save_every": 30,
        "gen_batch_size": 64,
        "micro_batch_size": 4,
    },
    "phase3-ceo": {
        "model_name": "Qwen/Qwen3-1.7B",
        "dtype": "bfloat16",
        "gradient_checkpointing": True,
        "topology": "ceo",
        "num_agents": 3,
        "num_targets": 6,
        "hops": 2,
        "num_shards": 10,
        "t_max_start": 50.0,
        "t_max_end": 65.0,
        "max_turns_per_agent": 14,
        "tasks_per_step": 4,
        "group_size": 8,
        "total_steps": 60,
        "ppo_epochs": 2,
        "lr": 2e-5,
        "kl_coef": 0.02,
        "temperature": 0.9,
        "sft_warmup_steps": 12,
        "sft_episodes": 48,
        "sft_source": "ceo",
        "sft_lr": 3e-5,
        "eval_every": 15,
        "eval_episodes": 12,
        "village_eval_agents": 6,
        "save_every": 30,
        "gen_batch_size": 64,
        "micro_batch_size": 4,
    },
    "scale-4b-ceo": {
        "model_name": "Qwen/Qwen3-4B",
        "dtype": "bfloat16",
        "gradient_checkpointing": True,
        "topology": "ceo",
        "num_agents": 3,
        "num_targets": 6,
        "hops": 2,
        "num_shards": 10,
        "t_max_start": 50.0,
        "t_max_end": 65.0,
        "max_turns_per_agent": 14,
        "tasks_per_step": 4,
        "group_size": 8,
        "total_steps": 60,
        "ppo_epochs": 2,
        "lr": 2e-5,
        "kl_coef": 0.02,
        "temperature": 0.9,
        "sft_warmup_steps": 12,
        "sft_episodes": 48,
        "sft_source": "ceo",
        "sft_lr": 3e-5,
        "eval_every": 15,
        "eval_episodes": 12,
        "village_eval_agents": 6,
        "save_every": 30,
        "gen_batch_size": 64,
        "micro_batch_size": 4,
    },
    "scale-8b-ceo": {
        "model_name": "Qwen/Qwen3-8B",
        "dtype": "bfloat16",
        "gradient_checkpointing": True,
        "topology": "ceo",
        "num_agents": 3,
        "num_targets": 6,
        "hops": 2,
        "num_shards": 10,
        "t_max_start": 50.0,
        "t_max_end": 65.0,
        "max_turns_per_agent": 14,
        "tasks_per_step": 4,
        "group_size": 8,
        "total_steps": 60,
        "ppo_epochs": 2,
        "lr": 1.5e-5,
        "kl_coef": 0.02,
        "temperature": 0.9,
        "sft_warmup_steps": 12,
        "sft_episodes": 48,
        "sft_source": "ceo",
        "sft_lr": 2e-5,
        "eval_every": 15,
        "eval_episodes": 12,
        "village_eval_agents": 6,
        "save_every": 30,
        "gen_batch_size": 32,
        "micro_batch_size": 2,
    },
}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train an LLM agent swarm with RLCR.")
    p.add_argument(
        "--preset",
        choices=sorted(_PRESETS.keys()),
        default=None,
        help="Optional hyperparameter preset (overridden by explicit flags)",
    )
    p.add_argument("--model", dest="model_name", type=str, default=None)
    p.add_argument("--dtype", type=str, default=None)
    p.add_argument("--topology", choices=["peers", "ceo"], default=None)
    p.add_argument("--num-agents", type=int, default=None)
    p.add_argument("--num-targets", type=int, default=None)
    p.add_argument("--hops", type=int, default=None)
    p.add_argument("--num-shards", type=int, default=None)
    p.add_argument("--coupling", type=float, default=None)
    p.add_argument("--no-comm", action="store_true", help="Disable message board & DMs")
    p.add_argument("--t-max-start", type=float, default=None)
    p.add_argument("--t-max-end", type=float, default=None)
    p.add_argument(
        "--reward-mode",
        choices=["time_cap", "latency_penalty", "no_pressure"],
        default=None,
    )
    p.add_argument("--latency-beta", type=float, default=None)
    p.add_argument("--tasks-per-step", type=int, default=None)
    p.add_argument("--group-size", type=int, default=None)
    p.add_argument("--total-steps", type=int, default=None)
    p.add_argument("--ppo-epochs", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--kl-coef", type=float, default=None)
    p.add_argument("--lora-r", type=int, default=None)
    p.add_argument("--sft-warmup-steps", type=int, default=None)
    p.add_argument("--sft-source", choices=["mixed", "unorganized", "coordinated", "ceo"], default=None)
    p.add_argument("--gen-batch-size", type=int, default=None)
    p.add_argument("--micro-batch-size", type=int, default=None)
    p.add_argument("--max-seq-len", type=int, default=None)
    p.add_argument("--eval-every", type=int, default=None)
    p.add_argument("--eval-episodes", type=int, default=None)
    p.add_argument("--village-eval-agents", type=int, default=None)
    p.add_argument("--save-every", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--output-dir", type=str, default=None)
    p.add_argument("--wandb-project", type=str, default=None)
    p.add_argument("--wandb-run-name", type=str, default=None)
    return p


def main() -> None:
    args = build_parser().parse_args()
    overrides: Dict[str, object] = {}
    if args.preset is not None:
        overrides.update(_PRESETS[args.preset])

    for key, val in vars(args).items():
        if key in ("preset", "no_comm") or val is None:
            continue
        overrides[key] = val

    if args.no_comm:
        overrides["communication_enabled"] = False

    cfg = RLCRConfig(**overrides)
    trainer = RLCRTrainer(cfg)
    trainer.train()


if __name__ == "__main__":
    main()
