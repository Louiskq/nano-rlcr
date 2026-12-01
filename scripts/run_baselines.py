#!/usr/bin/env python3
"""Run Phase 1 baseline benchmarks and export SVG 'Signs of Life' visuals.

Verifies the environment's incentive geometry before GPU training:
- Solo (N=1) runs out of time on sequential shard scans.
- Independent Parallel (N=4, board OFF) splits shards cleanly but fails on
  cross-shard multi-hop chains because no single agent holds every hop.
- Unorganized Comm (N=4, board ON, random scan) communicates but wastes time
  on duplicate shard reads.
- Coordinated Swarm (N=2, N=4, board ON, partitioned) divides shards, shares
  discoveries on the board, and dominates the performance-latency Pareto curve.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

from nano_rlcr.env import (
    GraphConfig,
    LatencyConfig,
    SwarmSimulator,
    generate_instance,
)
from nano_rlcr.eval import (
    BenchmarkSummary,
    CoordinatedSwarmPolicy,
    IndependentParallelPolicy,
    SoloPolicy,
    UnorganizedCommPolicy,
    aggregate_diagnostics,
    render_pareto_svg,
    render_swimlane_svg,
)


def _format_table(summaries: List[BenchmarkSummary]) -> str:
    header = (
        "| Policy | N | Board | Return @ T_max | 100% Solve | Elapsed (s) "
        "| Unique Shards | Dup Read % | Comm tok/min | Total Tokens |"
    )
    sep = (
        "|---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|"
    )
    rows = [header, sep]
    for s in summaries:
        board_str = "ON" if s.communication_enabled else "OFF"
        rows.append(
            f"| {s.label} | {s.num_agents} | {board_str} | "
            f"{s.mean_return * 100:5.1f}% | {s.solve_100_rate * 100:5.1f}% | "
            f"{s.mean_elapsed_time:6.1f} | {s.mean_unique_shards:5.1f} | "
            f"{s.mean_duplicate_read_rate * 100:5.1f}% | "
            f"{s.mean_comm_tokens_per_min:6.1f} | {s.mean_total_gen_tokens:6.0f} |"
        )
    return "\n".join(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run nano-rlcr Phase 1 baselines.")
    parser.add_argument("--episodes", type=int, default=32, help="Number of eval seeds")
    parser.add_argument("--t-max", type=float, default=95.0, help="Derived latency cap (s)")
    parser.add_argument("--shards", type=int, default=24, help="Number of shards")
    parser.add_argument("--targets", type=int, default=8, help="Number of target questions")
    parser.add_argument("--hops", type=int, default=3, help="Hops per target chain")
    parser.add_argument("--coupling", type=float, default=1.0, help="Cross-shard coupling [0..1]")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("assets"),
        help="Directory to write SVG figures",
    )
    args = parser.parse_args()

    graph_cfg = GraphConfig(
        num_targets=args.targets,
        hops=args.hops,
        num_shards=args.shards,
        coupling=args.coupling,
        distractors_per_shard=2,
    )
    latency_cfg = LatencyConfig(t_max=args.t_max)
    instances = [generate_instance(seed=1000 + i, config=graph_cfg) for i in range(args.episodes)]

    experiments = [
        ("Solo (N=1)", 1, False, SoloPolicy()),
        ("Independent Parallel (N=4)", 4, False, IndependentParallelPolicy()),
        ("Unorganized Comm (N=4)", 4, True, UnorganizedCommPolicy(seed=7)),
        ("Coordinated Swarm (N=2)", 2, True, CoordinatedSwarmPolicy()),
        ("Coordinated Swarm (N=4)", 4, True, CoordinatedSwarmPolicy()),
    ]

    summaries: List[BenchmarkSummary] = []
    sample_swarm4_rollout = None
    sample_solo_rollout = None

    for label, n_agents, comm_on, policy in experiments:
        sim = SwarmSimulator(latency=latency_cfg, communication_enabled=comm_on)
        rollouts = sim.run_batch(instances, policy, num_agents=n_agents)
        summaries.append(aggregate_diagnostics(label, rollouts))
        if label == "Coordinated Swarm (N=4)":
            sample_swarm4_rollout = rollouts[0]
        elif label == "Solo (N=1)":
            sample_solo_rollout = rollouts[0]

    print(
        f"\n=== nano-rlcr Phase 1 Baseline Benchmark "
        f"(episodes={args.episodes}, shards={args.shards}, targets={args.targets}, "
        f"hops={args.hops}, coupling={args.coupling}, T_max={args.t_max:.0f}s) ===\n"
    )
    print(_format_table(summaries))

    # Coupling ablation check: show that coupling=0.0 makes independent parallel viable
    uncoupled_cfg = GraphConfig(
        num_targets=args.targets,
        hops=args.hops,
        num_shards=args.shards,
        coupling=0.0,
        distractors_per_shard=2,
    )
    uncoupled_instances = [
        generate_instance(seed=2000 + i, config=uncoupled_cfg) for i in range(args.episodes)
    ]
    indep_uncoupled = aggregate_diagnostics(
        "Independent Parallel (N=4, coupling=0.0)",
        SwarmSimulator(latency=latency_cfg, communication_enabled=False).run_batch(
            uncoupled_instances, IndependentParallelPolicy(), num_agents=4
        ),
    )
    print(
        f"\nCoupling ablation (N=4, board OFF): "
        f"coupling=1.0 -> {summaries[1].mean_return*100:.1f}% | "
        f"coupling=0.0 -> {indep_uncoupled.mean_return*100:.1f}%"
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pareto_path = args.out_dir / "pareto_baselines.svg"
    pareto_path.write_text(
        render_pareto_svg(summaries, t_max=args.t_max), encoding="utf-8"
    )
    print(f"\nWrote {pareto_path}")

    if sample_swarm4_rollout is not None:
        swimlane_path = args.out_dir / "swimlane_swarm4.svg"
        swimlane_path.write_text(
            render_swimlane_svg(
                sample_swarm4_rollout,
                title="Coordinated Swarm (N=4, Shared Board) — Parallel Swimlane Trace",
            ),
            encoding="utf-8",
        )
        print(f"Wrote {swimlane_path}")

    if sample_solo_rollout is not None:
        solo_path = args.out_dir / "swimlane_solo.svg"
        solo_path.write_text(
            render_swimlane_svg(
                sample_solo_rollout,
                title="Solo Agent (N=1) — Sequential Swimlane Trace",
            ),
            encoding="utf-8",
        )
        print(f"Wrote {solo_path}")


if __name__ == "__main__":
    main()
