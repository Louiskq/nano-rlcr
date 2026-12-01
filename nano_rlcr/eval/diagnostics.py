"""'Signs of Life' diagnostics for RLCR swarm evaluation.

Implements the diagnostic metrics recommended in General Reasoning's
"How to Train a Swarm" post:
1. Useful work vs. team size (unique shard coverage & env-action tokens vs. duplicates)
2. Communication intensity (board + DM tokens per rollout-minute)
3. Performance-latency Pareto curve (mean anytime return vs. derived elapsed time)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

from nano_rlcr.env.simulator import SwarmRollout


@dataclass(frozen=True)
class RolloutDiagnostics:
    """Per-rollout 'Signs of Life' diagnostic summary."""

    seed: int
    num_agents: int
    communication_enabled: bool
    anytime_return: float
    elapsed_time: float
    t_max: float
    solved_targets: int
    total_targets: int
    unique_shards_read: int
    total_shard_reads: int
    duplicate_shard_reads: int
    duplicate_read_rate: float
    wrong_submissions: int
    duplicate_submissions: int
    total_gen_tokens: int
    env_action_tokens: int
    comm_action_tokens: int
    board_messages: int
    dm_messages: int
    comm_tokens_per_min: float
    useful_work_units: float  # unique_shards_read + solved_targets


@dataclass(frozen=True)
class BenchmarkSummary:
    """Aggregated diagnostics across a batch of evaluation rollouts."""

    label: str
    num_agents: int
    communication_enabled: bool
    num_episodes: int
    mean_return: float
    mean_elapsed_time: float
    solve_100_rate: float
    mean_unique_shards: float
    mean_duplicate_read_rate: float
    mean_comm_tokens_per_min: float
    mean_total_gen_tokens: float
    mean_useful_work: float
    pareto_curve: Tuple[Tuple[float, float], ...]  # (time_sec, mean_anytime_return)


def diagnose_rollout(rollout: SwarmRollout) -> RolloutDiagnostics:
    """Extract all 'Signs of Life' metrics from a completed SwarmRollout."""
    ep = rollout.episode
    total_reads = ep.total_shard_reads
    dup_rate = (ep.duplicate_shard_reads / total_reads) if total_reads > 0 else 0.0
    wrong_subs = sum(1 for s in ep.submissions if not s.correct and not s.duplicate)
    dup_subs = sum(1 for s in ep.submissions if s.duplicate)

    duration_min = max(rollout.elapsed_time / 60.0, 1e-6)
    comm_tokens = rollout.board.total_comm_tokens() + rollout.total_comm_tokens
    comm_per_min = comm_tokens / duration_min

    return RolloutDiagnostics(
        seed=rollout.instance.seed,
        num_agents=rollout.num_agents,
        communication_enabled=rollout.communication_enabled,
        anytime_return=rollout.anytime_return,
        elapsed_time=rollout.elapsed_time,
        t_max=rollout.latency_config.t_max,
        solved_targets=len(ep.solved_targets),
        total_targets=len(rollout.instance.targets),
        unique_shards_read=len(ep.unique_shards_read),
        total_shard_reads=total_reads,
        duplicate_shard_reads=ep.duplicate_shard_reads,
        duplicate_read_rate=dup_rate,
        wrong_submissions=wrong_subs,
        duplicate_submissions=dup_subs,
        total_gen_tokens=rollout.total_gen_tokens,
        env_action_tokens=rollout.total_env_tokens,
        comm_action_tokens=rollout.total_comm_tokens,
        board_messages=len(rollout.board.board_messages),
        dm_messages=len(rollout.board.direct_messages),
        comm_tokens_per_min=comm_per_min,
        useful_work_units=float(len(ep.unique_shards_read) + len(ep.solved_targets)),
    )


def aggregate_diagnostics(
    label: str,
    rollouts: Sequence[SwarmRollout],
    num_time_points: int = 41,
) -> BenchmarkSummary:
    """Aggregate per-rollout metrics and compute the mean performance-latency curve."""
    if not rollouts:
        raise ValueError("rollouts must be non-empty")

    diags = [diagnose_rollout(r) for r in rollouts]
    n = len(diags)
    t_max = max(r.latency_config.t_max for r in rollouts)

    # Sample anytime_return(t) on a uniform time grid [0, t_max]
    grid: List[Tuple[float, float]] = []
    for i in range(num_time_points):
        t = (t_max * i) / max(num_time_points - 1, 1)
        avg_ret = sum(r.episode.anytime_return(at_time=t) for r in rollouts) / n
        grid.append((t, avg_ret))

    return BenchmarkSummary(
        label=label,
        num_agents=diags[0].num_agents,
        communication_enabled=diags[0].communication_enabled,
        num_episodes=n,
        mean_return=sum(d.anytime_return for d in diags) / n,
        mean_elapsed_time=sum(d.elapsed_time for d in diags) / n,
        solve_100_rate=sum(1 for d in diags if d.solved_targets == d.total_targets) / n,
        mean_unique_shards=sum(d.unique_shards_read for d in diags) / n,
        mean_duplicate_read_rate=sum(d.duplicate_read_rate for d in diags) / n,
        mean_comm_tokens_per_min=sum(d.comm_tokens_per_min for d in diags) / n,
        mean_total_gen_tokens=sum(d.total_gen_tokens for d in diags) / n,
        mean_useful_work=sum(d.useful_work_units for d in diags) / n,
        pareto_curve=tuple(grid),
    )
