# nano-rlcr

A minimal, readable implementation of **Reinforcement Learning from Collective Rewards (RLCR)** for learning how to train AI agent swarms — inspired by General Reasoning's [*How to Train a Swarm*](https://www.gr.inc/blog/how-to-train-a-swarm) (Avalon-M1).

## Why `nano-rlcr`?

Training a swarm with RL is subtly different from training a single reasoning model:
- **Task reward alone does not incentivize parallelism.** Without time pressure, a single sequential agent can get the exact same reward as a swarm.
- **Naive parallelism does not incentivize communication.** If subtasks are completely independent, parallel independent rollouts beat a communicating team.
- **Flat collective advantage** applies one group-relative scalar advantage $A_i$ across *every generated token of every agent* in a swarm rollout, with no temporal discounting ($\gamma = 1$, $\lambda = 1$).

`nano-rlcr` strips this down to a clean, fast, pure-Python multi-agent environment + causal logical-clock simulator (Phase 1), designed to plug directly into a single-GH200 LoRA RLCR trainer (Phase 2).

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

## Quickstart

```bash
# Requires Python 3.10+ (zero external dependencies for Phase 1!)
uv venv && uv pip install -e ".[dev]"

# Run unit tests (determinism, causality, T_max cutoff, RLCR advantages, incentive gradient)
.venv/bin/pytest -v

# Reproduce the Phase 1 benchmark table & regenerate SVG charts in assets/
.venv/bin/python scripts/run_baselines.py
```

## Repo Structure

```text
nano-rlcr/
├── nano_rlcr/
│   ├── env/
│   │   ├── research_graph.py   # Procedural multi-hop graph generator + anytime verifier
│   │   ├── primitives.py       # Minimal XML tool parser + causal MessageBoard/DM state
│   │   └── simulator.py        # Event-driven logical-clock simulator + RLCR advantages
│   └── eval/
│       ├── baselines.py        # Solo, Independent Parallel, Unorganized, Coordinated heuristics
│       ├── diagnostics.py      # "Signs of Life" metrics & Pareto curve aggregation
│       └── swimlane.py         # Zero-dependency SVG swimlane & Pareto chart renderers
├── scripts/
│   ├── run_baselines.py        # Phase 1 benchmark & SVG generator
│   └── slurm_isambard.sh       # Parameterized Isambard-AI (GH200) Slurm script
├── tests/
│   └── test_env.py             # Environment, causality, advantage & incentive tests
└── assets/                     # Generated SVG charts & swimlane traces
```

## Running on Isambard-AI (GH200)

```bash
# On an Isambard-AI ARM64 node (build venv on the cluster — GH200 is aarch64)
sbatch -A <project-account> scripts/slurm_isambard.sh
```

## Roadmap

- [x] **Phase 1:** Procedural multi-hop research graph env, strict causal logical-clock simulator, RLCR reward/advantage regimes (`time_cap`, `latency_penalty`, `no_pressure`), heuristic baselines, "Signs of Life" diagnostics, and SVG swimlane/Pareto visualizers.
- [ ] **Phase 2:** PyTorch + LoRA RLCR trainer (Qwen 1.5B–4B) with batched rollouts, exact assistant-token loss masking, $T_{\max}$ curriculum schedule, and Isambard-AI GH200 training runs.
- [ ] **Phase 3:** Ablations & open questions from the post — latency-pressure ablation (`time_cap` vs. `latency_penalty` vs. `no_pressure`), **Village Problem** generalization (train at $N=2\text{–}3$, eval zero-shot at $N=6\text{–}8$), and optional CEO hire/fire topology.

## Reference

- General Reasoning, [*How to Train a Swarm*](https://www.gr.inc/blog/how-to-train-a-swarm) (November 2026)
- General Reasoning, *Avalon-M1: Reinforcement Learning from Collective Rewards* (October 2026)
