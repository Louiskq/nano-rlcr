# nano-rlcr

A small, from-scratch, and readable implementation of **Reinforcement Learning from Collective Rewards (RLCR)**. Based on General Reasoning's [*How to Train a Swarm*](https://www.gr.inc/blog/how-to-train-a-swarm) (Avalon-M1).

Training a swarm with RL is subtly different from training a single reasoning model. After reading the post, I wanted to train my own to get a deeper understanding of the subtleties.

In the end, I built a multi-agent research environment with a simulated clock. Agents acting in the environment are rewarded both for finishing fast and correctly.
A LoRA trainer was built in plain PyTorch. 
I ran 8 training runs on Qwen3 1.7B, 4B and 8B on GH200s on Isambard-AI.

**What didn't work:** 
In plain RLCR and identical agents, the agents were never able to learn to split up the work and just read the same shards in order.
Tightening the time limit just removed the learning signal.

**What did:** 
By letting one agent spawn other agents with different briefs, this symmetry broke down. In the best run, a 4B swarm of 6 agents solved 51/72 held-out
targets, against 31/72 for 8B working alone and 16/72 for 4B alone. 

This is a single seed and the best eval checkpoint, so it's a promising result rather than a settled one (see [Limitations](#limitations)).

## Background: why swarm RL is different

From the post:

- **Task reward alone does not incentivize parallelism.** Without time pressure, a single sequential agent can get the exact same reward as a swarm.
- **Naive parallelism does not incentivize communication.** If subtasks are completely independent, parallel independent rollouts beat a communicating team.

---

## Phase 1: The environment

Before spending GPU hours on training, I checked that the environment actually rewards coordination, using scripted baseline policies.

1. **Multi-hop research graph (`nano_rlcr/env/research_graph.py`):** Each procedural episode has $S=24$ shards and $M=8$ target questions, each needing a $H=3$-hop chain (`Project -> CODE -> SITE -> VALUE`). With `coupling=1.0`, every hop of a target is in a different shard, so the work can't be split cleanly between agents.
2. **Anytime return and a causal logical clock (`nano_rlcr/env/simulator.py`):** Each agent has its own clock $t_a$, which advances with the tokens it generates and the latency of its tool calls. Agents only see board posts and DMs with `timestamp <= t_a`. Rollouts stop at $T_{\max}$ and are scored by the fraction of targets solved by then.
3. **Primitives (`nano_rlcr/env/primitives.py`):** `read_shard`, `post_board`, `send_dm`, `submit`, `wait`, `done`.

### Scripted baselines (`episodes=32`, `shards=24`, `targets=8`, `hops=3`, `coupling=1.0`, `T_max=95s`)

These are hand-coded policies from `nano_rlcr/eval/baselines.py`, not trained models.

| Policy | N | Board | Return @ `T_max` | 100% Solve | Elapsed (s) | Unique Shards | Dup Read % | Comm tok/min | Total Tokens |
|---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|
| Solo (`N=1`) | 1 | OFF | 18.4% | 0.0% | 95.0 | 14.5 | 0.0% | 0.0 | 158 |
| Independent Parallel (`N=4`) | 4 | OFF | 2.7% | 0.0% | 37.5 | 24.0 | 0.0% | 0.0 | 247 |
| Unorganized Comm (`N=4`) | 4 | ON | 75.8% | 25.0% | 93.3 | 22.2 | 52.9% | 403.9 | 1502 |
| Coordinated Swarm (`N=2`) | 2 | ON | 86.3% | 31.2% | 94.4 | 23.5 | 0.0% | 200.7 | 798 |
| Coordinated Swarm (`N=4`) | 4 | ON | 100.0% | 100.0% | 49.7 | 24.0 | 0.0% | 408.4 | 818 |

> **Coupling ablation (`N=4`, board OFF):** `coupling=1.0` → 2.7% vs. `coupling=0.0` → 100.0%. Once a target's hops are spread across shards, agents have to communicate to solve it.

### Performance vs latency (scripted baselines)

![Performance-latency curve for the scripted baselines](assets/pareto_baselines.svg)

### Swimlane trace (scripted coordinated swarm, `N=4`, shared board)

![Scripted coordinated swarm N=4 swimlane trace](assets/swimlane_swarm4.svg)

---

## Phase 2: The trainer (`nano_rlcr/train/`)

A ~1,400-line trainer in PyTorch + HuggingFace + PEFT, with no RL framework, that runs on 1× NVIDIA GH200 (96 GB) on Isambard-AI:

- **Flat collective advantage:** one group-relative advantage $A_i$ is applied to every generated token of every agent in a swarm rollout, with no discounting ($\gamma = 1$, $\lambda = 1$).
- **Batched multi-turn rollouts (`policy.py`):** batches all ready agent turns across `tasks_per_step × group_size` episodes into chunked, left-padded `model.generate(...)` calls. The generated token counts drive the logical clock.
- **Assistant-only loss masking (`trajectory.py`):** the loss only covers each agent's own generated tokens, masking out system prompts, shard text, tool feedback and incoming board messages.
- **KL penalty without a second model in memory (`rlcr.py` + `loss.py`):** clipped GRPO-style surrogate loss plus Schulman's non-negative KL estimator, using the base model (via `model.disable_adapter()`) as the reference.
- **$T_{\max}$ curriculum and optional SFT warmup:** linearly moves `t_max_start -> t_max_end` over training. Optional `--sft-warmup-steps` defaults to `--sft-source unorganized`, which teaches the XML tool syntax without showing how to split the shards.
- **Periodic held-out evals and plots:** evaluates held-out seeds as Solo (`N=1`), Swarm with the board off, Swarm with the board on, and zero-shot at `N=6` after training at `N=3` (the post's "Village Problem"). Writes `training_curves.svg`, `plots/pareto_step_*.svg` and `plots/swimlane_step_*.svg`.

---

## Phase 2 results: plain RLCR (Qwen3-1.7B)

I ran three reward regimes with no SFT warmup (`Qwen/Qwen3-1.7B`, LoRA `r=16`, `N=3` agents, `10` shards, `6` targets, `2` hops, `G=8` / `96` agent trajectories per step, `lr=2e-5`, `kl_coef=0.01`), one GH200 each. The time-cap and latency-penalty runs both shrink $T_{\max}$ from 75s to 55s; the latency-penalty run also subtracts a penalty for time taken.

| Run | Reward Regime | Steps (Non-Zero Grad) | Early Return (Steps 0–9) | Late Return (Last 10) | Dup Read % | Held-Out Eval @ `55s` |
|---|---|---:|---:|---:|---:|---:|
| `rlcr-timecap` | Hard `T_max` (`75→55s`) | 80 (26) | 8.7% | 0.0% *(cliff @ step 40)* | 66.9% | 0.0% |
| `rlcr-latpen` | Latency penalty (`β=0.35`), `T_max` `75→55s` | 80 (33) | 8.6% | 0.0% *(cliff @ step 40)* | 66.8% | 0.0% |
| `rlcr-nopressure` | No latency pressure (`180s` train) | 69 (69) | 8.3% | 11.1% *(at `180s`)* | 71.9% | 0.0% |

![Phase 2 RLCR reward-regime runs](assets/gh200_ablation_curves.svg)

### What these runs showed

None of the three 1.7B runs learned to coordinate:

- **The agents didn't split up the work.** Duplicate reads stayed at ~67% (2/3) in every run, which is what you get when all 3 agents read the same shards. The agents differ only by name in their prompt, so they behave identically.
- **Tightening the time limit killed learning.** Below ~65s, no rollout could finish, every advantage was 0, and there were no updates after step 40.
- **No time pressure just meant slower solving.** Return rose from 8.3% to 11.1%, but duplicate reads got worse (72%).

This is why Phase 3 uses an increasing time limit and lets one agent spawn the others.

### Bugs and fixes along the way

- **Qwen3 multi-turn `<think>` mask shift:** `apply_chat_template(..., enable_thinking=False)` inserts `<think>\n\n</think>\n\n` only on the last turn when `add_generation_prompt=True`. That shifted naive prefix-length masks by +4 tokens into the following `user` turns. Fixed with character-offset mapping (`return_offsets_mapping=True`) in [trajectory.py](nano_rlcr/train/trajectory.py).
- **KL explosion after SFT:** after the SFT warmup, computing KL against the pre-SFT base weights via `disable_adapter()` sent KL to `16,755`. Fixed by merging the warmup weights (`merge_and_unload`) and attaching a fresh LoRA adapter, so RLCR starts at `KL = 0.0`.
- **~5× faster rollouts:** merging LoRA weights during decoding (`merge_adapter`/`unmerge_adapter`), batching agents whose clocks are close (`clock <= min_clock + 0.5 * min_msg_latency`), and computing log-probs with `-F.cross_entropy` together removed a 95 GB OOM and cut rollout time per step from `105s` to `~22s`.

---

## Phase 3: Breaking the symmetry with CEO spawning (Qwen3-1.7B)

To test whether giving agents different roles breaks the symmetry, I added a `<tool name="spawn_agent">brief</tool>` primitive (`topology="ceo"`). `agent_0` starts alone and spawns workers mid-episode, each with its own brief. All agents share one policy and one collective advantage. I also added a 12-step SFT warmup (with the reference re-anchored afterwards) and an increasing $T_{\max}$ curriculum (`45→60s` for fixed peers, `50→65s` for CEO).

| Run | Topology & Regime | Non-Zero Grad Steps | Train Return (First 10 → Last 10) | Dup Read % | Comm (tok/min) | Best Held-Out Eval (Swarm / Solo / Board-OFF / Village `N=6`) |
|---|---|---:|---:|---:|---:|---|
| `p3-timecap` | Fixed Peers (`45→60s`) | 2 / 60 | 0.0% → 0.0% | 65.8% | 2.2 | 0.0% / 0.0% / 0.0% / 0.0% |
| `p3-nopressure` | Fixed Peers (`180s` train) | 51 / 51 | 3.1% → 6.7% *(16.7% @ step 50)* | 69.1% | 111.3 | 0.0% / 1.4% / 0.0% / 0.0% *(at `60s`)* |
| `p3-ceo` | CEO `spawn_agent` (`50→65s`) | 56 / 60 | 0.6% → 8.2% *(peak 14.1%)* | 44.5% | 193.5 | 9.7% / 5.6% / 6.9% / 5.6% *(Step 44)* |

![Phase 3: CEO spawning vs fixed peers](assets/phase3_ceo_vs_peers.svg)

### CEO spawning vs fixed peers

1. **Spawning broke the symmetry.** Fixed peers stayed at ~66% duplicate reads. The CEO agent starts alone (steps 0–9: `dup = 1.1%`, `comm = 2.3 tok/min`), learned to spawn workers with different briefs, and communication rose to ~208 tok/min. Duplicate reads stayed ~22 points below fixed peers, and train return rose in every 10-step window (`0.6% → 1.9% → 4.8% → 5.6% → 7.8% → 8.2%`).
2. **The held-out gains are small.** At step 44 (`65s` eval on unseen graphs), the swarm with the board solved 7/72 targets, against 5/72 with the board off and 4/72 solo. That's a gap of a few targets on one seed, so it's suggestive at best.
3. **More agents didn't help at 1.7B.** Trained with 3 agents and tested zero-shot with 6, it solved 4/72, the same as solo. This matches the post's Village Problem, though the 4B run below behaved differently.

### Swimlane trace (trained CEO swarm, `p3-ceo`, step 44 held-out eval)

![Trained CEO swarm swimlane trace](assets/phase3_ceo_swimlane_step44.svg)

---

## Scaling study: Qwen3 1.7B → 4B → 8B

The same CEO recipe (`topology="ceo"`, train at `N=3`, zero-shot eval at `N=6` with a `65s` deadline, 12-step SFT warmup, `T_max: 50→65s`) at three model sizes. The aim was to test two claims from the post: that the base model's priors limit what collective training can learn, and that coordination only pays off once the task is too big for one agent.

Held-out columns are from the best eval checkpoint, out of 72 targets.

| Model (Job) | Steps (Non-Zero) | Train Return (Start → End / Peak) | Comm (tok/min) | Held-Out Solo (`N=1`) | Held-Out Swarm (`N=3`) | Held-Out Village (`N=6`) | What it learned |
|---|---:|---:|---:|---:|---:|---:|---|
| `Qwen3-1.7B` (`9030073`) | 60 (56) | 0.6% → 8.2% *(14.1%)* | 193.5 | 5.6% | 9.7% | 5.6% | Spawns workers, weak at combining results |
| `Qwen3-4B` (`9034747`) | 53 (53) | 6.9% → 34.5% *(51.0%)* | 301 → 230 | 22.2% | 33.3% | 70.8% | Spawns workers, messages get shorter |
| `Qwen3-8B` (`9034748`) | 60 (60) | 7.6% → 27.3% *(51.0%)* | 31 → 13 | 43.1% | 26.4% | 23.6% | Mostly stops spawning |

![Scaling under RLCR (1.7B -> 4B -> 8B)](assets/scaling_1_7b_4b_8b.svg)

### Held-out performance vs latency (4B, step 44)

![Qwen3-4B step 44 performance-latency curve](assets/scale_4b_pareto_step44.svg)

### What the scaling runs showed

1. **4B with 6 agents beat 8B alone.** At the same `65s` deadline on unseen graphs, the 4B swarm at `N=6` solved 51/72 targets, against 31/72 for 8B solo and 16/72 for 4B solo. This is one seed and the best checkpoint.
2. **4B's gain looks like parallel pass@k rather than true division of labor.** At step 44, turning the board *off* at `N=3` scored slightly higher (27/72, 37.5%) than leaving it on (24/72, 33.3%), and duplicate reads stayed high (57% at `N=3`, 74% at `N=6`). Because the team gets credit if *any* agent solves a target, 6 noisy 4B agents (`p ≈ 0.22` solo) predict $1 - (1 - 0.22)^6 \approx 77.5\%$, close to the 70.8% observed.
3. **4B's messages got shorter as it improved.** Communication rose to a peak of ~426 tok/min as the CEO learned to spawn and broadcast, then fell to ~230 while train return kept rising (`17% → 34.5%`, peak `51.0%`).
4. **8B mostly stopped spawning.** At step 0 it already solved more alone (15/72) than as a swarm (7/72). My guess is that on a 10-shard graph, the ~2s spawn cost and coordination delay cost 8B more time than they saved, so training pushed it towards solving alone (communication `31 → 13 tok/min`, solo `15/72 → 31/72`). A larger graph would test this (see [Next ideas](#next-ideas)).

---

## Limitations

- Every run is a single seed.
- Held-out evals are 12 episodes × 6 targets = 72 targets, so a gap of a few targets is within noise.
- Held-out numbers are from the best eval checkpoint, picked using the same eval set, which inflates them.
- Training only used a 10-shard, 2-hop graph. The Phase 1 baselines use a larger 24-shard, 3-hop graph.
- The Phase 1 baselines are scripted policies, not trained ones.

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

# 3. Phase 2: plain RLCR on Qwen3-1.7B, three reward regimes
PRESET=gh200 REWARD_MODE=time_cap        sbatch -A <project-account> scripts/slurm_isambard.sh
PRESET=gh200 REWARD_MODE=latency_penalty sbatch -A <project-account> scripts/slurm_isambard.sh
PRESET=gh200 REWARD_MODE=no_pressure     sbatch -A <project-account> scripts/slurm_isambard.sh

# 4. Phase 3: fixed peers vs CEO spawning on Qwen3-1.7B
PRESET=phase3 REWARD_MODE=time_cap    sbatch -A <project-account> scripts/slurm_isambard.sh
PRESET=phase3 REWARD_MODE=no_pressure sbatch -A <project-account> scripts/slurm_isambard.sh
PRESET=phase3-ceo                     sbatch -A <project-account> scripts/slurm_isambard.sh

# 5. Scaling study (the 1.7B row is the phase3-ceo run)
PRESET=scale-4b-ceo sbatch -A <project-account> scripts/slurm_isambard.sh
PRESET=scale-8b-ceo sbatch -A <project-account> scripts/slurm_isambard.sh
```

## Repo Structure

```text
nano-rlcr/
├── nano_rlcr/
│   ├── env/
│   │   ├── research_graph.py   # Procedural multi-hop graph generator + anytime verifier
│   │   ├── primitives.py       # XML tool parser + causal message board / DM state
│   │   └── simulator.py        # Event-driven logical-clock simulator + RLCR advantages
│   ├── eval/
│   │   ├── baselines.py        # Scripted Solo, Independent Parallel, Unorganized, Coordinated policies
│   │   ├── diagnostics.py      # Eval metrics & Pareto curve aggregation
│   │   └── swimlane.py         # SVG swimlane, Pareto & training curves
│   └── train/
│       ├── config.py           # RLCRConfig, T_max curriculum & ablation settings
│       ├── trajectory.py       # Assistant-only token loss masking
│       ├── loss.py             # Clipped RLCR surrogate + Schulman KL loss
│       ├── policy.py           # Left-padded batched HuggingFace CausalLM policy
│       └── rlcr.py             # RLCRTrainer (optional SFT warmup, LoRA updates, evals)
├── scripts/
│   ├── run_baselines.py        # Phase 1 benchmark & SVG generator
│   ├── train_rlcr.py           # Training CLI, with a preset for each run above
│   ├── plot_ablation.py        # Phase 2 figure
│   ├── plot_phase3.py          # Phase 3 figure
│   ├── plot_scaling.py         # Scaling study figure
│   ├── setup_isambard.sh       # One-time ARM64 venv setup on Isambard-AI
│   └── slurm_isambard.sh       # Isambard-AI (GH200) Slurm script
├── tests/
│   ├── test_env.py             # Environment, causality, advantage & incentive tests
│   └── test_train.py           # Masking, RLCR loss & tiny-LM end-to-end tests
└── assets/                     # Generated SVG charts & swimlane traces
```

## Next ideas

- Run more seeds and report the final checkpoint, not the best one.
- Push 4B from parallel pass@k into true division of labor (e.g., on a larger graph where a single agent can't read enough shards to solve targets alone).
- Run `Qwen3-8B` on a larger 24–36-shard, 3-hop graph, where solving alone shouldn't keep up.
- Add a vLLM rollout worker to speed up training steps.
- Compare per-agent credit assignment with the flat collective advantage.

## Reference

- General Reasoning, [*How to Train a Swarm*](https://www.gr.inc/blog/how-to-train-a-swarm) (November 2026)
- General Reasoning, *Avalon-M1: Reinforcement Learning from Collective Rewards* (October 2026)
