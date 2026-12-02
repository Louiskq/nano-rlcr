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

## Phase 2 Empirical Results (3× NVIDIA GH200 on Isambard-AI)

We ran a controlled 3-way reward-regime ablation with pure zero-shot RLCR (`sft_warmup_steps=0`, `Qwen/Qwen3-1.7B`, LoRA `r=16`, `N=3` agents, `10` shards, `6` targets, `2` hops, `G=8` / `96` agent trajectories per step, `lr=2e-5`, `kl_coef=0.01`):

| Run | Reward Regime | Steps (Non-Zero Grad) | Early Return (Steps 0–9) | Late Return (Last 10) | Dup Read % | Held-Out Eval @ `55s` |
|---|---|---:|---:|---:|---:|---:|
| `rlcr-timecap` | Hard `T_max` (`75→55s`) | 80 (26) | 8.7% | 0.0% *(cliff @ step 40)* | 66.9% | 0.0% |
| `rlcr-latpen` | Explicit latency penalty (`β=0.35`) | 80 (33) | 8.6% | 0.0% *(cliff @ step 40)* | 66.8% | 0.0% |
| `rlcr-nopressure` | No latency pressure (`180s` train) | 69 (69) | 8.3% | **11.1%** *(at `180s`)* | 71.9% | 0.0% |

![Isambard-AI GH200 RLCR Ablations](assets/gh200_ablation_curves.svg)

### What These Runs Taught Us (Honest Diagnosis)

Rather than hiding a negative zero-shot result, these 229 GH200 RLCR steps directly reproduced **three core phenomena** highlighted in General Reasoning's post:

1. **Symmetry Collapse (`dup ≈ 66.7% = 2/3`) & Base-Model Prior Limits:**
   All 3 copies of `Qwen3-1.7B` share identical weights and only differ by `agent_0` / `agent_1` / `agent_2` in the system prompt. Even at `temperature = 1.0` across ~7,300 swarm rollouts, all 3 agents kept opening `S00, S01, S02, ...` together and never stumbled upon shard partitioning — leaving RLCR with zero positive-advantage division-of-labor trajectories to reinforce.
2. **Tightening `T_max` Into a Zero-Variance Cliff:**
   Once `T_max` dropped below `~65s` (Step 40), a symmetric sequential scan could no longer read all 10 shards in time, collapsing group variance (`0/40` non-zero updates after Step 40) and communication (`88 → 1 tok/min`). This empirically validates why Avalon-M1 uses an **increasing** time-limit curriculum rather than tightening before coordination exists.
3. **No-Pressure Slowdown:**
   Removing latency pressure (`T_max = 180s`) gave `69/69` non-zero gradient steps and lifted slow return (`8.3% → 11.1%`), **while duplicate reads worsened to `72%` and `55s` eval stayed `0.0%`** — confirming that task reward alone reinforces slow sequential solving rather than parallelism.

### Engineering Lessons Caught Along the Way
- **Qwen3 multi-turn `<think>` mask shift:** `apply_chat_template(..., enable_thinking=False)` inserts `<think>\n\n</think>\n\n` only on the last turn when `add_generation_prompt=True`, shifting naive prefix-length masks by +4 tokens into subsequent `user` turns. Fixed via exact character-offset mapping (`return_offsets_mapping=True`) in [trajectory.py](nano_rlcr/train/trajectory.py).
- **Post-SFT reference KL explosion:** Computing KL against pre-SFT base weights via `disable_adapter()` after SFT warmup blew KL up to `16,755`. Fixed by merging warmup weights (`merge_and_unload`) and re-attaching a fresh LoRA adapter so RLCR always starts at `KL = 0.0`.
- **~10× faster GH200 rollouts:** Merging LoRA weights during decode (`merge_adapter`/`unmerge_adapter`) + causal simultaneous-clock batching (`clock <= min_clock + 0.5 * min_msg_latency`) + `-F.cross_entropy` log-probs eliminated a 95 GB OOM and cut step rollouts from `105s` to `~22s`.

---

## Phase 3: Breaking Symmetry with Avalon-M1 CEO Spawning (`3× NVIDIA GH200`)

To test whether explicit role differentiation breaks the 1.7B symmetry trap, we added a causal `<tool name="spawn_agent">brief</tool>` primitive (`topology="ceo"`, where `agent_0` starts alone and hires workers mid-episode with distinct assignments — all sharing one policy and one flat collective RLCR advantage) alongside a gentle 12-step anchored-reference SFT warmup and an **increasing** `T_max` curriculum (`45→60s` / `50→65s`):

| Run | Topology & Regime | Non-Zero Grad Steps | Train Return (First 10 → Last 10) | Dup Read % | Comm (tok/min) | Peak Held-Out Eval (Swarm / Solo / Board-OFF / Village `N=6`) |
|---|---|---:|---:|---:|---:|---|
| `p3-timecap` | Fixed Peers (`45→60s`) | 2 / 60 | 0.0% → 0.0% | 65.8% | 2.2 | 0.0% / 0.0% / 0.0% / 0.0% |
| `p3-nopressure` | Fixed Peers (`180s` train) | 51 / 51 | 3.1% → 6.7% *(16.7% @ step 50)* | 69.1% | 111.3 | 0.0% / 1.4% / 0.0% / 0.0% *(at `60s`)* |
| **`p3-ceo`** | **CEO `spawn_agent` (`50→65s`)** | **56 / 60** | **0.6% → 8.2%** *(13.7× gain, peak 14.1%)* | **44.5%** | **193.5** | **9.7% / 5.6% / 6.9% / 5.6%** *(Step 44)* |

![Phase 3 GH200 CEO Spawning vs Fixed Peers](assets/phase3_ceo_vs_peers.svg)

### Why CEO Spawning Worked Where Fixed Peers Failed
1. **Structural symmetry breaking:** Fixed peer copies start with nearly identical contexts and stay stuck reading `S00, S01, ...` together (`dup ≈ 66%`). In `topology="ceo"`, `agent_0` starts alone (Steps 0–9: `dup = 1.1%`, `comm = 2.3 tok/min`) and learns under RLCR to hire specialists with distinct briefs — pushing `comm` up **~100×** (`2 → 208 tok/min`), keeping `dup` ~22 points below fixed peers, and lifting train return monotonically (`0.6% → 1.9% → 4.8% → 5.6% → 7.8% → 8.2%`).
2. **Board communication genuinely carries signal on held-out graphs:** At Step 44 (`65s` unseen eval), `p3-ceo` Swarm Board ON (**`9.7%`**) beat both Solo (**`5.6%`**, 1.7×) and Board OFF (**`6.9%`**).
3. **The Village Problem reproduced:** Evaluating the `N=3`-trained CEO policy zero-shot at `N=6` (`village = 5.6%`) degraded back to Solo performance — directly mirroring the *Village Problem* open question in General Reasoning's post.

### Real GH200 Trained CEO Swarm Swimlane (`p3-ceo`, Step 44 Held-Out Eval)

![Phase 3 Trained CEO Swarm Swimlane Trace](assets/phase3_ceo_swimlane_step44.svg)

---

## Base-Model Scaling Study (`Qwen3-1.7B → 4B → 8B`, Isambard-AI GH200)

Running the **exact same CEO RLCR recipe** (`topology="ceo"`, `N=3` train $\to$ `N=6` zero-shot Village eval @ `65s`, 12-step anchored SFT, `T_max: 50→65s`) across three model scales directly validates two core claims from General Reasoning's post: **base-model priors gate collective learning**, and **coordination overhead only pays when the task outgrows a solo agent**.

| Model (Job) | Steps (Non-Zero) | Train Return (Start → End / Peak) | Comm (tok/min) | Held-Out Solo (`N=1`) | Held-Out Swarm (`N=3`) | Held-Out Village (`N=6`) | Emergent Strategy |
|---|---:|---:|---:|---:|---:|---:|---|
| `Qwen3-1.7B` (`9030073`) | 60 (56) | 0.6% → 8.2% *(14.1%)* | 193.5 | 5.6% | 9.7% | 5.6% | Breaks symmetry, weak synthesis |
| **`Qwen3-4B` (`9034747`)** | **53 (53)** | **6.9% → 34.5%** *(**51.0%**)* | **301 → 230** | **22.2%** | **33.3%** | **70.8%** *(3.2× Solo!)* | **Full collective scaling + compact messaging** |
| `Qwen3-8B` (`9034748`) | 60 (60) | 7.6% → 27.3% *(**51.0%**)* | 31 → 13 | **43.1%** | 26.4% | 23.6% | **Suppresses spawning (solo beats overhead @ 10 shards)** |

![Base-Model Scaling under RLCR (1.7B -> 4B -> 8B)](assets/scaling_1_7b_4b_8b.svg)

### Real GH200 Held-Out Pareto Curve (`Qwen3-4B`, Step 44 — `Village N=6 = 70.8%`)

![Qwen3-4B Step 44 Performance-Latency Pareto Curve](assets/scale_4b_pareto_step44.svg)

### Headline Takeaways
1. **Collective scaling beats 2× model size at matched latency:** At the exact same `65s` deadline on unseen graphs, the RLCR-trained **`Qwen3-4B` collective (`70.8%` at `N=6`) beat `Qwen3-8B` Solo (`43.1%`) by +27.7 percentage points** — and jumped **3.2×** over `Qwen3-4B` Solo (`22.2%`).
2. **Concise emergent communication on `4B`:** Communication intensity first surged (`255 → 426 tok/min`) as the CEO learned to spawn & broadcast, then compressed (`426 → 230 tok/min`) while accuracy kept climbing (`17% → 34.5%`, peak `51.0%`).
3. **Why `Qwen3-8B` chose Solo (reproducing Avalon-M1's horizon trade-off):** At Step 0, `8B` already scored `20.8%` Solo vs. `9.7%` Swarm — on a 10-shard graph, paying `+2s` spawn overhead + coordination latency slowed `8B` down relative to solving solo, so RLCR rationally suppressed spawning (`comm: 31 → 13 tok/min`) and doubled solo accuracy (`20.8% → 43.1%`). Scaling `8B` onto a longer-horizon `24–36`-shard graph is where `8B` collectives would overtake `8B` solo.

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
- [x] **Phase 2:** PyTorch + LoRA RLCR trainer (Qwen3-1.7B) with batched rollouts, exact offset-mapped assistant-token masking, zero-VRAM LoRA reference KL, Village Problem eval, Isambard-AI GH200 Slurm scripts, and 3-way zero-shot reward-regime ablation (`time_cap` vs. `latency_penalty` vs. `no_pressure`).
- [x] **Phase 3:** Mixed diversity SFT warmup with post-SFT reference anchoring, Avalon-M1 increasing $T_{\max}$ curriculum, and causal CEO `spawn_agent` dynamic spawning — breaking the 1.7B symmetry trap on GH200.
- [x] **Scaling Study (`1.7B → 4B → 8B`):** Verified base-model scaling under identical CEO RLCR on Isambard-AI GH200 — **`Qwen3-4B` collective hits `70.8%` zero-shot at `N=6` (3.2× Solo, +27.7 pts over `Qwen3-8B` Solo)** while `8B` demonstrates the short-horizon solo-vs-overhead regime shift.
- [ ] **Next ideas:** Run `Qwen3-8B` on a harder `24–36`-shard / 3-hop horizon so solo can no longer keep up, add a vLLM rollout worker for 5× higher step throughput, and test per-agent credit assignment vs. flat RLCR advantage.

## Reference

- General Reasoning, [*How to Train a Swarm*](https://www.gr.inc/blog/how-to-train-a-swarm) (November 2026)
- General Reasoning, *Avalon-M1: Reinforcement Learning from Collective Rewards* (October 2026)
