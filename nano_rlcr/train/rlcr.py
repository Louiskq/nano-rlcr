"""Core RLCR (Reinforcement Learning from Collective Rewards) trainer.

Implements the full Avalon-M1 / General Reasoning training loop for a single
shared LLM policy with LoRA on one GPU (e.g. Isambard-AI GH200, 96 GB HBM3):

1. Optional cold-start SFT warmup (teaches XML tool syntax without leaking
   shard-partitioning strategy when ``sft_source="unorganized"``).
2. For each RLCR step:
   - Compute deadline ``T_max`` from the increasing curriculum schedule.
   - Sample ``tasks_per_step`` procedural research graphs and run ``group_size``
     parallel swarm rollouts per task via ``SwarmSimulator.run_batch``.
   - Score each rollout under ``time_cap`` / ``latency_penalty`` / ``no_pressure``
     and compute one flat collective advantage ``A_i`` per rollout (GRPO).
   - Tokenize every agent's multi-turn transcript with exact assistant-only
     loss masking (observations, shard text, and incoming board posts masked).
   - Compute ``old_logprobs`` (active adapter) and ``ref_logprobs`` (frozen base
     model via ``model.disable_adapter()`` — zero extra VRAM!).
   - Run ``ppo_epochs`` of micro-batched clipped RLCR + Schulman KL updates.
3. Periodically evaluate "Signs of Life" on held-out seeds:
   - Trained Swarm (board ON)
   - Trained Swarm (board OFF — communication ablation)
   - Trained Solo (N=1)
   - Village Problem zero-shot scaling (N = village_eval_agents)
   and export updated Pareto, Swimlane, and Training Curve SVGs.
"""

from __future__ import annotations

from contextlib import nullcontext
import json
from pathlib import Path
import random
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from nano_rlcr.env import (
    BatchPolicy,
    LatencyConfig,
    SwarmRollout,
    SwarmSimulator,
    compute_rlcr_advantages,
    generate_instance,
)
from nano_rlcr.eval import (
    CEOSwarmPolicy,
    CoordinatedSwarmPolicy,
    UnorganizedCommPolicy,
    aggregate_diagnostics,
    render_pareto_svg,
    render_swimlane_svg,
    render_training_curves_svg,
)
from nano_rlcr.train.config import RLCRConfig
from nano_rlcr.train.loss import (
    collate_trajectories,
    compute_rlcr_loss,
    compute_sft_loss,
    sequence_logprobs,
)
from nano_rlcr.train.policy import HFBatchPolicy
from nano_rlcr.train.trajectory import TokenizedTrajectory, extract_rollout_trajectories


def _resolve_dtype(dtype_str: str) -> torch.dtype:
    mapping = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    if dtype_str not in mapping:
        raise ValueError(f"Unsupported dtype: {dtype_str}")
    return mapping[dtype_str]


def load_lora_model_and_tokenizer(
    cfg: RLCRConfig,
    device: Optional[torch.device] = None,
) -> Tuple[Any, Any]:
    """Load an open-weight CausalLM + attach LoRA adapters."""
    try:
        from peft import LoraConfig, TaskType, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise ImportError(
            "Training requires the [train] extras: pip install -e '.[train]' "
            "(torch, transformers, peft, accelerate)."
        ) from exc

    target_device = device or torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    torch_dtype = _resolve_dtype(cfg.dtype)
    if target_device.type == "cpu" and torch_dtype == torch.float16:
        torch_dtype = torch.float32

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    try:
        base_model = AutoModelForCausalLM.from_pretrained(
            cfg.model_name,
            dtype=torch_dtype,
        )
    except TypeError:
        base_model = AutoModelForCausalLM.from_pretrained(
            cfg.model_name,
            torch_dtype=torch_dtype,
        )
    if cfg.gradient_checkpointing and hasattr(base_model, "gradient_checkpointing_enable"):
        base_model.gradient_checkpointing_enable()
        if hasattr(base_model, "enable_input_require_grads"):
            base_model.enable_input_require_grads()

    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=list(cfg.lora_target_modules),
        bias="none",
    )
    model = get_peft_model(base_model, lora_cfg)
    model.to(target_device)
    model.print_trainable_parameters()
    return model, tokenizer


class RLCRTrainer:
    """End-to-end RLCR trainer for LLM agent swarms."""

    def __init__(
        self,
        cfg: RLCRConfig,
        *,
        model: Optional[Any] = None,
        tokenizer: Optional[Any] = None,
        policy: Optional[BatchPolicy] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        self.cfg = cfg
        self.rng = random.Random(cfg.seed)
        torch.manual_seed(cfg.seed)

        if model is None or tokenizer is None:
            self.model, self.tokenizer = load_lora_model_and_tokenizer(
                cfg, device=device
            )
        else:
            self.model = model
            self.tokenizer = tokenizer

        self.device = device or next(self.model.parameters()).device
        self.pad_token_id = (
            getattr(self.tokenizer, "pad_token_id", None)
            if getattr(self.tokenizer, "pad_token_id", None) is not None
            else getattr(self.tokenizer, "eos_token_id", 0) or 0
        )

        self.policy: BatchPolicy = policy or HFBatchPolicy(
            self.model,
            self.tokenizer,
            max_new_tokens=cfg.max_new_tokens,
            temperature=cfg.temperature,
            top_p=cfg.top_p,
            gen_batch_size=cfg.gen_batch_size,
            max_prompt_tokens=max(256, cfg.max_seq_len - cfg.max_new_tokens),
            enable_thinking=cfg.enable_thinking,
            device=self.device,
        )

        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        if not trainable_params:
            raise ValueError("Model has no trainable parameters")
        self.optimizer = torch.optim.AdamW(
            trainable_params,
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
        )

        self.output_dir = Path(cfg.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        cfg.save_json(self.output_dir / "config.json")
        self.metrics_path = self.output_dir / "metrics.jsonl"
        self.history: List[Dict[str, Any]] = []
        self._wandb = self._maybe_init_wandb()

    def _maybe_init_wandb(self) -> Optional[Any]:
        if not self.cfg.wandb_project:
            return None
        try:
            import wandb

            wandb.init(
                project=self.cfg.wandb_project,
                name=self.cfg.wandb_run_name,
                config=self.cfg.to_dict(),
            )
            return wandb
        except ImportError:
            print("[warn] wandb not installed; logging to metrics.jsonl only.")
            return None

    def _forward_logprobs(
        self,
        batch: Dict[str, torch.Tensor],
        *,
        disable_adapter: bool = False,
    ) -> torch.Tensor:
        """Compute shifted per-token log-probs; optionally disable LoRA for ref policy."""
        ctx = (
            self.model.disable_adapter()
            if (disable_adapter and hasattr(self.model, "disable_adapter"))
            else nullcontext()
        )
        with ctx:
            outputs = self.model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                use_cache=False,
            )
            logits = outputs.logits if hasattr(outputs, "logits") else outputs
        return sequence_logprobs(logits, batch["input_ids"])

    def run_sft_warmup(self) -> List[Dict[str, float]]:
        """Optional cold-start SFT on synthetic traces to teach valid XML tool syntax."""
        if self.cfg.sft_warmup_steps <= 0:
            return []

        graph_cfg = self.cfg.graph_config()
        lat_cfg = self.cfg.latency_config(step=0)
        demo_instances = [
            generate_instance(seed=50_000 + i, config=graph_cfg)
            for i in range(self.cfg.sft_episodes)
        ]
        sim = SwarmSimulator(
            latency=lat_cfg,
            communication_enabled=self.cfg.communication_enabled,
            topology=self.cfg.topology,
        )
        if self.cfg.topology == "ceo" or self.cfg.sft_source == "ceo":
            demo_rollouts = sim.run_batch(
                demo_instances, CEOSwarmPolicy(), num_agents=self.cfg.num_agents
            )
        elif self.cfg.sft_source == "coordinated":
            demo_rollouts = sim.run_batch(
                demo_instances, CoordinatedSwarmPolicy(), num_agents=self.cfg.num_agents
            )
        elif self.cfg.sft_source == "mixed":
            # 70% unorganized + 30% coordinated: injects just enough coordination
            # prior to break 1.7B symmetry collapse while leaving RLCR to amplify
            # division of labor under latency pressure.
            n_coord = max(1, int(round(0.30 * len(demo_instances))))
            coord_rollouts = sim.run_batch(
                demo_instances[:n_coord],
                CoordinatedSwarmPolicy(),
                num_agents=self.cfg.num_agents,
            )
            unorg_rollouts = sim.run_batch(
                demo_instances[n_coord:],
                UnorganizedCommPolicy(seed=self.cfg.seed),
                num_agents=self.cfg.num_agents,
            )
            demo_rollouts = coord_rollouts + unorg_rollouts
        else:
            demo_rollouts = sim.run_batch(
                demo_instances,
                UnorganizedCommPolicy(seed=self.cfg.seed),
                num_agents=self.cfg.num_agents,
            )

        trajs = extract_rollout_trajectories(
            demo_rollouts,
            self.tokenizer,
            max_seq_len=self.cfg.max_seq_len,
            skip_zero_advantage=False,
            enable_thinking=self.cfg.enable_thinking,
        )
        if not trajs:
            return []

        sft_opt = torch.optim.AdamW(
            [p for p in self.model.parameters() if p.requires_grad],
            lr=self.cfg.sft_lr,
            weight_decay=self.cfg.weight_decay,
        )
        # Iterate shuffled trajectories without replacement to avoid overfitting
        order = list(trajs)
        self.rng.shuffle(order)
        cursor = 0
        mb = min(self.cfg.micro_batch_size, len(order))

        logs: List[Dict[str, float]] = []
        self.model.train()
        for step in range(self.cfg.sft_warmup_steps):
            if cursor + mb > len(order):
                self.rng.shuffle(order)
                cursor = 0
            sample = order[cursor : cursor + mb]
            cursor += mb
            batch = collate_trajectories(
                sample, pad_token_id=self.pad_token_id, device=self.device
            )
            sft_opt.zero_grad(set_to_none=True)
            logprobs = self._forward_logprobs(batch, disable_adapter=False)
            loss, metrics = compute_sft_loss(logprobs, batch["loss_mask"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in self.model.parameters() if p.requires_grad],
                self.cfg.max_grad_norm,
            )
            sft_opt.step()
            logs.append(metrics)
            if (step + 1) % max(1, self.cfg.sft_warmup_steps // 5) == 0 or step == 0:
                print(
                    f"[SFT {step + 1:3d}/{self.cfg.sft_warmup_steps}] "
                    f"loss={metrics['sft_loss']:.4f} | tokens={metrics['assistant_tokens']:.0f}",
                    flush=True,
                )

        # Anchor the reference policy to the post-SFT weights so RLCR starts at
        # KL = 0 instead of pulling the policy back to the pre-SFT base model.
        if hasattr(self.model, "merge_and_unload"):
            from peft import LoraConfig, TaskType, get_peft_model

            merged_base = self.model.merge_and_unload()
            lora_cfg = LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                r=self.cfg.lora_r,
                lora_alpha=self.cfg.lora_alpha,
                lora_dropout=self.cfg.lora_dropout,
                target_modules=list(self.cfg.lora_target_modules),
                bias="none",
            )
            self.model = get_peft_model(merged_base, lora_cfg).to(self.device)
            if isinstance(self.policy, HFBatchPolicy):
                self.policy.model = self.model
            self.optimizer = torch.optim.AdamW(
                [p for p in self.model.parameters() if p.requires_grad],
                lr=self.cfg.lr,
                weight_decay=self.cfg.weight_decay,
            )
            print("  [SFT] Merged warmup weights into reference base & reset LoRA adapter.", flush=True)
        return logs

    def collect_step_rollouts(
        self, step: int
    ) -> Tuple[List[SwarmRollout], LatencyConfig]:
        """Collect ``tasks_per_step * group_size`` swarm rollouts & flat advantages."""
        graph_cfg = self.cfg.graph_config()
        lat_cfg = self.cfg.latency_config(step=step)
        rew_cfg = self.cfg.reward_config()

        base_seed = self.cfg.seed * 10_000 + step * self.cfg.tasks_per_step
        task_instances = [
            generate_instance(seed=base_seed + t, config=graph_cfg)
            for t in range(self.cfg.tasks_per_step)
        ]

        # Repeat each task group_size times so all rollouts run in one GPU batch
        batched_instances = [
            inst for inst in task_instances for _ in range(self.cfg.group_size)
        ]
        sim = SwarmSimulator(
            latency=lat_cfg,
            communication_enabled=self.cfg.communication_enabled,
            topology=self.cfg.topology,
        )
        all_rollouts = sim.run_batch(
            batched_instances, self.policy, num_agents=self.cfg.num_agents
        )

        # Compute flat collective advantage independently within each task's group
        g = self.cfg.group_size
        for t_idx in range(self.cfg.tasks_per_step):
            group = all_rollouts[t_idx * g : (t_idx + 1) * g]
            compute_rlcr_advantages(group, reward_config=rew_cfg)

        return all_rollouts, lat_cfg

    def rlcr_update(self, rollouts: Sequence[SwarmRollout]) -> Dict[str, float]:
        """Perform ``ppo_epochs`` of RLCR clipped surrogate + KL updates."""
        trajs = extract_rollout_trajectories(
            rollouts,
            self.tokenizer,
            max_seq_len=self.cfg.max_seq_len,
            skip_zero_advantage=True,
            enable_thinking=self.cfg.enable_thinking,
        )
        if not trajs:
            return {
                "loss": 0.0,
                "pg_loss": 0.0,
                "kl": 0.0,
                "clip_frac": 0.0,
                "mean_ratio": 1.0,
                "num_trajectories": 0.0,
                "assistant_tokens": 0.0,
                "skipped_zero_var": 1.0,
            }

        # Group trajectories into fixed micro-batches so precomputed old/ref
        # log-probs match the exact padding shape used during gradient steps.
        mb_size = max(1, self.cfg.micro_batch_size)
        micro_batches: List[Dict[str, torch.Tensor]] = []
        old_lp_cache: List[torch.Tensor] = []
        ref_lp_cache: List[Optional[torch.Tensor]] = []

        self.model.eval()
        with torch.no_grad():
            for start in range(0, len(trajs), mb_size):
                chunk = trajs[start : start + mb_size]
                batch = collate_trajectories(
                    chunk, pad_token_id=self.pad_token_id, device=self.device
                )
                old_lp = self._forward_logprobs(batch, disable_adapter=False).detach()
                ref_lp = (
                    self._forward_logprobs(batch, disable_adapter=True).detach()
                    if self.cfg.kl_coef > 0.0
                    else None
                )
                micro_batches.append(batch)
                old_lp_cache.append(old_lp)
                ref_lp_cache.append(ref_lp)

        # Clipped RLCR updates with gradient accumulation across all micro-batches
        self.model.train()
        agg: Dict[str, float] = {
            "loss": 0.0,
            "pg_loss": 0.0,
            "kl": 0.0,
            "clip_frac": 0.0,
            "mean_ratio": 0.0,
            "assistant_tokens": 0.0,
        }
        num_mb = len(micro_batches)
        total_updates = self.cfg.ppo_epochs * num_mb

        for _epoch in range(self.cfg.ppo_epochs):
            self.optimizer.zero_grad(set_to_none=True)
            for batch, old_lp, ref_lp in zip(micro_batches, old_lp_cache, ref_lp_cache):
                policy_lp = self._forward_logprobs(batch, disable_adapter=False)
                loss, m = compute_rlcr_loss(
                    policy_lp,
                    old_lp,
                    batch["loss_mask"],
                    batch["advantages"],
                    ref_logprobs=ref_lp,
                    clip_eps=self.cfg.clip_eps,
                    kl_coef=self.cfg.kl_coef,
                )
                (loss / num_mb).backward()
                for k in agg:
                    agg[k] += m[k]

            torch.nn.utils.clip_grad_norm_(
                [p for p in self.model.parameters() if p.requires_grad],
                self.cfg.max_grad_norm,
            )
            self.optimizer.step()

        for k in ("loss", "pg_loss", "kl", "clip_frac", "mean_ratio"):
            agg[k] /= max(1, total_updates)
        agg["assistant_tokens"] /= max(1, self.cfg.ppo_epochs)
        agg["num_trajectories"] = float(len(trajs))
        agg["skipped_zero_var"] = 0.0
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return agg

    def evaluate(self, step: int) -> Dict[str, Any]:
        """Run held-out 'Signs of Life' evaluation + Village Problem check."""
        graph_cfg = self.cfg.graph_config()
        lat_cfg = self.cfg.latency_config(step=None, for_eval=True)
        eval_instances = [
            generate_instance(seed=self.cfg.eval_seed_offset + i, config=graph_cfg)
            for i in range(self.cfg.eval_episodes)
        ]

        prev_temp = getattr(self.policy, "temperature", None)
        if prev_temp is not None:
            self.policy.temperature = self.cfg.eval_temperature

        try:
            configs: List[Tuple[str, int, bool]] = [
                (f"Solo (N=1)", 1, False),
                (f"Swarm Board OFF (N={self.cfg.num_agents})", self.cfg.num_agents, False),
                (f"Swarm Board ON (N={self.cfg.num_agents})", self.cfg.num_agents, True),
            ]
            if self.cfg.village_eval_agents > self.cfg.num_agents:
                configs.append(
                    (
                        f"Village Zero-Shot (N={self.cfg.village_eval_agents})",
                        self.cfg.village_eval_agents,
                        True,
                    )
                )

            summaries = []
            sample_swarm_rollout = None
            eval_metrics: Dict[str, Any] = {}

            for label, n_agents, comm_on in configs:
                topo = "peers" if n_agents == 1 else self.cfg.topology
                sim = SwarmSimulator(
                    latency=lat_cfg, communication_enabled=comm_on, topology=topo
                )
                rollouts = sim.run_batch(eval_instances, self.policy, num_agents=n_agents)
                summary = aggregate_diagnostics(label, rollouts)
                summaries.append(summary)

                key_prefix = (
                    "eval_solo"
                    if n_agents == 1
                    else (
                        "eval_board_off"
                        if not comm_on
                        else (
                            "eval_village"
                            if n_agents == self.cfg.village_eval_agents
                            and n_agents > self.cfg.num_agents
                            else "eval_swarm"
                        )
                    )
                )
                eval_metrics[f"{key_prefix}_return"] = summary.mean_return
                eval_metrics[f"{key_prefix}_elapsed"] = summary.mean_elapsed_time
                eval_metrics[f"{key_prefix}_dup_read"] = summary.mean_duplicate_read_rate
                eval_metrics[f"{key_prefix}_comm_tpm"] = summary.mean_comm_tokens_per_min
                eval_metrics[f"{key_prefix}_useful_work"] = summary.mean_useful_work

                if key_prefix == "eval_swarm" and rollouts:
                    sample_swarm_rollout = rollouts[0]

            plots_dir = self.output_dir / "plots"
            plots_dir.mkdir(parents=True, exist_ok=True)
            (plots_dir / f"pareto_step_{step:04d}.svg").write_text(
                render_pareto_svg(
                    summaries,
                    t_max=lat_cfg.t_max,
                    title=f"RLCR Step {step} — Performance vs. Derived Latency",
                ),
                encoding="utf-8",
            )
            if sample_swarm_rollout is not None:
                (plots_dir / f"swimlane_step_{step:04d}.svg").write_text(
                    render_swimlane_svg(
                        sample_swarm_rollout,
                        title=f"RLCR Step {step} — Swarm (N={self.cfg.num_agents}) Trace",
                    ),
                    encoding="utf-8",
                )
            return eval_metrics
        finally:
            if prev_temp is not None:
                self.policy.temperature = prev_temp

    def save_checkpoint(self, step: int) -> Path:
        ckpt_dir = self.output_dir / "checkpoints" / f"step_{step:04d}"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        if hasattr(self.model, "save_pretrained"):
            self.model.save_pretrained(ckpt_dir)
        else:
            torch.save(self.model.state_dict(), ckpt_dir / "model.pt")
        if hasattr(self.tokenizer, "save_pretrained"):
            self.tokenizer.save_pretrained(ckpt_dir)
        return ckpt_dir

    def _log_record(self, record: Dict[str, Any]) -> None:
        self.history.append(record)
        with self.metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        if self._wandb is not None:
            self._wandb.log(record, step=int(record["step"]))

    def train(self) -> List[Dict[str, Any]]:
        """Run optional SFT warmup followed by the full RLCR training loop."""
        print(
            f"Starting RLCR | model={self.cfg.model_name} | N={self.cfg.num_agents} | "
            f"reward={self.cfg.reward_mode} | T_max={self.cfg.t_max_start:.0f}->{self.cfg.t_max_end:.0f}s | "
            f"steps={self.cfg.total_steps}"
        )
        if self.cfg.sft_warmup_steps > 0:
            self.run_sft_warmup()

        for step in range(self.cfg.total_steps):
            t0 = time.perf_counter()
            rollouts, lat_cfg = self.collect_step_rollouts(step)
            rollout_sec = time.perf_counter() - t0

            summary = aggregate_diagnostics("train", rollouts)
            if step == 0 and rollouts and rollouts[0].agents and rollouts[0].agents[0].turns:
                sample_out = rollouts[0].agents[0].turns[0].raw_output.replace("\n", " | ")[:220]
                print(f"  [sample turn 0] {sample_out}", flush=True)

            t1 = time.perf_counter()
            update_metrics = self.rlcr_update(rollouts)
            update_sec = time.perf_counter() - t1

            print(
                f"[Step {step:4d}/{self.cfg.total_steps}] "
                f"T_max={lat_cfg.t_max:5.1f}s | ret={summary.mean_return*100:5.1f}% | "
                f"dup={summary.mean_duplicate_read_rate*100:4.1f}% | "
                f"comm={summary.mean_comm_tokens_per_min:5.1f} tok/m | "
                f"loss={update_metrics['loss']:+.4f} | kl={update_metrics['kl']:.4f} | "
                f"rollout={rollout_sec:.1f}s update={update_sec:.1f}s",
                flush=True,
            )

            record: Dict[str, Any] = {
                "step": step,
                "t_max": lat_cfg.t_max,
                "train_return": summary.mean_return,
                "train_solve_100": summary.solve_100_rate,
                "train_elapsed": summary.mean_elapsed_time,
                "train_dup_read": summary.mean_duplicate_read_rate,
                "train_comm_tpm": summary.mean_comm_tokens_per_min,
                "train_useful_work": summary.mean_useful_work,
                "train_tokens": summary.mean_total_gen_tokens,
                "rollout_sec": rollout_sec,
                "update_sec": update_sec,
                **update_metrics,
            }

            if self.cfg.eval_every > 0 and (
                step == 0
                or (step + 1) % self.cfg.eval_every == 0
                or step == self.cfg.total_steps - 1
            ):
                t_eval = time.perf_counter()
                eval_metrics = self.evaluate(step)
                eval_sec = time.perf_counter() - t_eval
                record["eval_sec"] = eval_sec
                record.update(eval_metrics)
                print(
                    f"  [Eval {step:4d}] solo={eval_metrics.get('eval_solo_return', 0)*100:4.1f}% | "
                    f"board_off={eval_metrics.get('eval_board_off_return', 0)*100:4.1f}% | "
                    f"swarm={eval_metrics.get('eval_swarm_return', 0)*100:4.1f}% | "
                    f"village={eval_metrics.get('eval_village_return', 0)*100:4.1f}% | "
                    f"({eval_sec:.1f}s)",
                    flush=True,
                )

            self._log_record(record)
            (self.output_dir / "training_curves.svg").write_text(
                render_training_curves_svg(self.history), encoding="utf-8"
            )

            if self.cfg.save_every > 0 and (
                (step + 1) % self.cfg.save_every == 0
                or step == self.cfg.total_steps - 1
            ):
                ckpt = self.save_checkpoint(step)
                print(f"  -> Saved checkpoint: {ckpt}", flush=True)

        if self._wandb is not None:
            self._wandb.finish()
        return self.history
