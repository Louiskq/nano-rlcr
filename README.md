# nano-rlcr

A minimal, readable implementation of **Reinforcement Learning from Collective Rewards (RLCR)** for learning how to train AI agent swarms — inspired by General Reasoning's [*How to Train a Swarm*](https://www.gr.inc/blog/how-to-train-a-swarm) (Avalon-M1).

## Why `nano-rlcr`?

Training a swarm with RL is subtly different from training a single reasoning model:
- **Task reward alone does not incentivize parallelism.** Without time pressure, a single sequential agent can get the exact same reward as a swarm.
- **Naive parallelism does not incentivize communication.** If subtasks are completely independent, parallel independent rollouts beat a communicating team.
- **Flat collective advantage** applies one group-relative scalar advantage $A_i$ across *every generated token of every agent* in a swarm rollout, with no temporal discounting ($\gamma = 1$, $\lambda = 1$).

`nano-rlcr` strips this down to a clean, hackable multi-agent environment + causal logical-clock simulator (Phase 1) and a single-GPU PyTorch + LoRA RLCR trainer built for Isambard-AI GH200 (Phase 2).

---

## Phase 1: Verified Incentive Geometry

Before spending GPU hours on RLCR, we verify that the environment has the exact incentive gradient needed for collective inference-time scaling:

1. **Multi-hop Research Graph (`nano_rlcr/env/research_graph.py`)**: Each procedural episode has $S=24$ shards and $M=8$ target questions requiring $H=3$-hop chains (`Project -> CODE -> SITE -> VALUE`). When `coupling=1.0`, every hop of a target lives in a different shard — making the task **imperfectly parallelizable**.
2. **Anytime Return + Causal Logical Clock (`nano_rlcr/env/simulator.py`)**: Each agent maintains its own derived-latency clock $t_a$ (advancing by generation tokens + tool latency). Agents only see board broadcasts and DMs with `timestamp <= t_a`. Rollouts halt at $T_{\max}$ and are scored by the fraction of targets solved by $T_{\max}$.
3. **Minimal Primitives (`nano_rlcr/env/primitives.py`)**: `read_shard`, `post_board`, `send_dm`, `submit`, `wait`, `done`.

### Baseline Results (`episodes=32`, `shards=24`, `targets=8`, `hops=3`, `coupling=1.0`, `T_max=95s`)

| Policy | N | Board | Return @ `T_max` | 100% Solve | Elapsed (s) | Unique Shards | Dup Read % | Comm tok/min | Total Tokens |
|---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|
| Solo (`N=1`) | 1 | OFF | 18.4% | 0.0% | 95.0 | 14.5 | 0.0% | 0.0 | 158 |
| Independent Parallel (`N=4`) | 4 | OFF | 2.7% | 0.0% | 37.5 | 24.0 | 0.0% | 0.0 | 247 |
| Unorganized Comm (`N=4`) | 4 | ON | 75.8% | 25.0% | 93.3 | 22.2 | 52.9% | 403.9 | 1502 |
| Coordinated Swarm (`N=2`) | 2 | ON | 86.3% | 31.2% | 94.4 | 23.5 | 0.0% | 200.7 | 798 |
| **Coordinated Swarm (`N=4`)** | **4** | **ON** | **100.0%** | **100.0%** | **49.7** | **24.0** | **0.0%** | **408.4** | **818** |

> **Coupling ablation (`N=4`, board OFF):** `coupling=1.0` $\to$ **2.7%** vs. `coupling=0.0` $\to$ **100.0%**. Communication becomes strictly necessary once dependencies cross shard boundaries.

### Performance–Latency Pareto Curve

![Collective Inference-Time Scaling Pareto Curve](assets/pareto_baselines.svg)

### Parallel Swarm Swimlane Trace (`N=4`, Shared Board)

![Coordinated Swarm N=4 Swimlane Trace](assets/swimlane_swarm4.svg)

---

## Phase 2: LoRA RLCR Trainer (`nano_rlcr/train/`)

A ~500-line, framework-free PyTorch + HuggingFace + PEFT RLCR trainer designed for 1× **NVIDIA GH200 (96 GB HBM3)** on Isambard-AI:

- **Batched multi-turn rollout collection (`policy.py`):** Plugs directly into `SwarmSimulator.run_batch`, batching all ready agent turns across `tasks_per_step × group_size` parallel episodes into chunked left-padded `model.generate(...)` calls with exact generated token counts driving the logical clock.
- **Exact assistant-only token loss masking (`trajectory.py`):** Uses incremental prefix tokenization so `loss_mask = 1` *only* on each agent's own assistant tokens — strictly masking out system prompts, shard text, tool feedback, and incoming board messages.
- **Zero-extra-VRAM KL penalty (`rlcr.py` + `loss.py`):** Computes clipped GRPO/RLCR surrogate loss with flat collective advantages plus Schulman's non-negative KL estimator against the frozen base model via `model.disable_adapter()`.
- **Avalon-M1 $T_{\max}$ curriculum & optional cold-start SFT:** Linearly ramps `t_max_start -> t_max_end` over training. Optional `--sft-warmup-steps` defaults to `--sft-source unorganized` (teaches valid XML tool syntax without leaking shard-partitioning strategy).
- **Automatic "Signs of Life" evals & SVG dashboards:** Periodically evaluates held-out seeds on **Solo (`N=1`)**, **Swarm Board OFF**, **Swarm Board ON**, and **Village Problem zero-shot scaling** (train `N=3` $\to$ test `N=6`), writing `training_curves.svg`, `plots/pareto_step_*.svg`, and `plots/swimlane_step_*.svg`.

---

## Quickstart

### Local (macOS / Linux CPU — Phase 1 baselines & unit tests)

```bash
uv venv && uv pip install -e ".[dev]"

# Run unit tests (environment, causality, assistant masking, RLCR loss, tiny-LM end-to-end)
.venv/bin/pytest -v

# Reproduce the Phase 1 benchmark table & regenerate SVG charts in assets/
.venv/bin/python scripts/run_baselines.py
```

### Training on Isambard-AI (NVIDIA GH200, ARM64)

```bash
# 1. One-time ARM64 venv setup on Isambard (do not copy a macOS/x86 venv)
bash scripts/setup_isambard.sh

# 2. Fast smoke run (Qwen2.5-1.5B-Instruct, 10 steps)
PRESET=smoke sbatch -A <project-account> scripts/slurm_isambard.sh

# 3. Full GH200 RLCR run (Qwen2.5-3B-Instruct, N=3 -> Village eval N=6, time_cap curriculum)
PRESET=gh200 sbatch -A <project-account> scripts/slurm_isambard.sh

# 4. Latency-pressure ablations (compare directly against time_cap)
PRESET=gh200 REWARD_MODE=latency_penalty sbatch -A <project-account> scripts/slurm_isambard.sh
PRESET=gh200 REWARD_MODE=no_pressure     sbatch -A <project-account> scripts/slurm_isambard.sh
```

## Repo Structure

```text
nano-rlcr/
├── nano_rlcr/
│   ├── env/
│   │   ├── research_graph.py   # Procedural multi-hop graph generator + anytime verifier
│   │   ├── primitives.py       # Minimal XML tool parser + causal MessageBoard/DM state
│   │   └── simulator.py        # Event-driven logical-clock simulator + RLCR advantages
│   ├── eval/
│   │   ├── baselines.py        # Solo, Independent Parallel, Unorganized, Coordinated heuristics
│   │   ├── diagnostics.py      # "Signs of Life" metrics & Pareto curve aggregation
│   │   └── swimlane.py         # Zero-dependency SVG swimlane, Pareto & training curves
│   └── train/
│       ├── config.py           # RLCRConfig, T_max curriculum & ablation knobs
│       ├── trajectory.py       # Incremental-prefix assistant-only token loss masking
│       ├── loss.py             # Pure-PyTorch clipped RLCR surrogate + Schulman KL loss
│       ├── policy.py           # Left-padded batched HuggingFace CausalLM policy
│       └── rlcr.py             # RLCRTrainer (optional SFT warmup, LoRA updates, evals)
├── scripts/
│   ├── run_baselines.py        # Phase 1 benchmark & SVG generator
│   ├── train_rlcr.py           # Phase 2 RLCR training CLI (smoke & gh200 presets)
│   ├── setup_isambard.sh       # One-time ARM64 venv setup on Isambard-AI
│   └── slurm_isambard.sh       # Parameterized Isambard-AI (GH200) Slurm script
├── tests/
│   ├── test_env.py             # Environment, causality, advantage & incentive tests
│   └── test_train.py           # Masking isolation, RLCR loss & tiny-LM end-to-end tests
└── assets/                     # Generated SVG charts & swimlane traces
```

## Roadmap

- [x] **Phase 1:** Procedural multi-hop research graph env, strict causal logical-clock simulator, RLCR reward/advantage regimes (`time_cap`, `latency_penalty`, `no_pressure`), heuristic baselines, "Signs of Life" diagnostics, and SVG swimlane/Pareto visualizers.
- [x] **Phase 2:** PyTorch + LoRA RLCR trainer (Qwen 1.5B–4B) with batched rollouts, exact assistant-token loss masking, zero-VRAM LoRA reference KL, $T_{\max}$ curriculum schedule, Village Problem eval, and Isambard-AI GH200 Slurm scripts.
- [ ] **Phase 3:** Full GH200 training results & ablations in README (`time_cap` vs. `latency_penalty` vs. `no_pressure`, Village Problem $N=3 \to N=6/8$), plus optional CEO hire/fire dynamic spawning topology.

## Reference

- General Reasoning, [*How to Train a Swarm*](https://www.gr.inc/blog/how-to-train-a-swarm) (November 2026)
- General Reasoning, *Avalon-M1: Reinforcement Learning from Collective Rewards* (October 2026)
