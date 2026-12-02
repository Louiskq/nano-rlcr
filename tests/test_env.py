"""Unit tests for nano-rlcr environment, causality, RLCR advantages, and incentives."""

from __future__ import annotations

import pytest

from nano_rlcr.env import (
    GraphConfig,
    LatencyConfig,
    MessageBoard,
    RewardConfig,
    RolloutRequest,
    RolloutResponse,
    SwarmSimulator,
    compute_rlcr_advantages,
    compute_rollout_rewards,
    generate_instance,
    parse_actions,
)
from nano_rlcr.eval import (
    CEOSwarmPolicy,
    CoordinatedSwarmPolicy,
    IndependentParallelPolicy,
    SoloPolicy,
    UnorganizedCommPolicy,
    aggregate_diagnostics,
    render_pareto_svg,
    render_swimlane_svg,
)


def test_graph_determinism_and_coupling() -> None:
    cfg_coupled = GraphConfig(num_targets=6, hops=3, num_shards=18, coupling=1.0)
    a = generate_instance(seed=42, config=cfg_coupled)
    b = generate_instance(seed=42, config=cfg_coupled)
    assert a == b
    for t in a.targets:
        assert len(t.chain) == 4
        # With coupling=1.0 across 3 disjoint bands, all 3 hops live in distinct shards
        assert len(set(t.shard_ids)) == 3

    cfg_uncoupled = GraphConfig(num_targets=6, hops=3, num_shards=18, coupling=0.0)
    u = generate_instance(seed=42, config=cfg_uncoupled)
    for t in u.targets:
        assert len(set(t.shard_ids)) == 1


def test_parse_actions() -> None:
    text = (
        "Let me post the clue and read the next shard.\n"
        '<tool name="post_board">Project-Kestrel-10 -> SIGMA-42</tool>\n'
        '<tool name="read_shard">S05</tool>\n'
        '<tool name="submit" target="T0">XENON-123</tool>'
    )
    actions = parse_actions(text, max_tools=2)
    assert len(actions) == 2
    assert actions[0].name == "post_board"
    assert actions[0].content == "Project-Kestrel-10 -> SIGMA-42"
    assert actions[1].name == "read_shard"
    assert actions[1].content == "S05"

    actions_3 = parse_actions(text, max_tools=3)
    assert actions_3[2].name == "submit"
    assert actions_3[2].attrs["target"] == "T0"
    assert actions_3[2].content == "XENON-123"


def test_board_strict_causality() -> None:
    board = MessageBoard(enabled=True)
    m1 = board.post("agent_0", "early fact", timestamp=10.0)
    m2 = board.post("agent_0", "future fact", timestamp=20.0)
    assert m1 is not None and m2 is not None

    # Agent at t=15s must see m1 (t=10s) and NEVER see m2 (t=20s)
    visible_15 = board.unread_board("agent_1", now=15.0, after_id=0)
    assert [m.content for m in visible_15] == ["early fact"]

    # Sender does not receive its own broadcast back as unread
    visible_self = board.unread_board("agent_0", now=25.0, after_id=0)
    assert visible_self == []

    # At t=20s, agent_1 sees m2 when passing after_id=m1.msg_id
    visible_20 = board.unread_board("agent_1", now=20.0, after_id=m1.msg_id)
    assert [m.content for m in visible_20] == ["future fact"]


def test_simulator_enforces_t_max_cutoff() -> None:
    inst = generate_instance(seed=1, config=GraphConfig(num_targets=4, hops=2, num_shards=8))
    # T_max=2.0s is too short to complete a 6.0s read_shard
    sim = SwarmSimulator(latency=LatencyConfig(t_max=2.0, read_shard_sec=6.0))
    rollout = sim.run_episode(inst, SoloPolicy(), num_agents=1)
    assert rollout.episode.total_shard_reads == 0
    assert rollout.anytime_return == 0.0
    assert rollout.elapsed_time <= 2.0


def test_simulator_causality_during_rollout() -> None:
    """Verify no agent ever receives a board message with timestamp > its current clock."""
    inst = generate_instance(seed=9, config=GraphConfig(num_targets=6, hops=3, num_shards=18))
    sim = SwarmSimulator(latency=LatencyConfig(t_max=100.0), communication_enabled=True)
    rollout = sim.run_episode(inst, CoordinatedSwarmPolicy(), num_agents=4)

    import re
    ts_re = re.compile(r"\[agent_\d+ @ t=(\d+\.\d+)s\]")
    for agent in rollout.agents:
        for turn in agent.turns:
            for match in ts_re.findall(turn.observation):
                msg_ts = float(match)
                assert msg_ts <= turn.start_time + 1e-6, (
                    f"Causality violation: {agent.agent_id} at t={turn.start_time}s "
                    f"saw message from t={msg_ts}s"
                )


def test_rlcr_rewards_and_flat_collective_advantage() -> None:
    inst = generate_instance(seed=7, config=GraphConfig(num_targets=8, hops=3, num_shards=24))
    lat = LatencyConfig(t_max=95.0)
    r_solo = SwarmSimulator(latency=lat, communication_enabled=False).run_episode(
        inst, SoloPolicy(), num_agents=1
    )
    r_swarm = SwarmSimulator(latency=lat, communication_enabled=True).run_episode(
        inst, CoordinatedSwarmPolicy(), num_agents=4
    )

    # 1. Time-cap mode: faster higher-progress swarm gets positive advantage, solo negative
    advs = compute_rlcr_advantages([r_solo, r_swarm], RewardConfig(mode="time_cap"))
    assert advs[1] > 0.0
    assert advs[0] < 0.0
    assert pytest.approx(sum(advs), abs=1e-5) == 0.0

    # 2. Explicit latency penalty rewards faster completion at matched task return
    r_fast = SwarmSimulator(latency=LatencyConfig(t_max=300.0), communication_enabled=True).run_episode(
        inst, CoordinatedSwarmPolicy(), num_agents=4
    )
    r_slow = SwarmSimulator(latency=LatencyConfig(t_max=300.0), communication_enabled=False).run_episode(
        inst, SoloPolicy(), num_agents=1
    )
    assert r_fast.anytime_return == 1.0
    assert r_slow.anytime_return == 1.0
    assert r_fast.elapsed_time < r_slow.elapsed_time
    rews = compute_rollout_rewards(
        [r_slow, r_fast], RewardConfig(mode="latency_penalty", latency_beta=0.3)
    )
    assert rews[1] > rews[0]

    # 3. Zero-variance group yields zero advantages (no NaN)
    advs_flat = compute_rlcr_advantages([r_fast, r_fast], RewardConfig(mode="time_cap"))
    assert advs_flat == [0.0, 0.0]


def test_incentive_gradient_swarm_beats_solo_and_no_comm() -> None:
    """Core Phase 1 sanity check: prove our environment rewards parallel coordination."""
    cfg = GraphConfig(num_targets=8, hops=3, num_shards=24, coupling=1.0)
    lat = LatencyConfig(t_max=95.0)
    instances = [generate_instance(seed=500 + i, config=cfg) for i in range(12)]

    solo = aggregate_diagnostics(
        "Solo",
        SwarmSimulator(latency=lat, communication_enabled=False).run_batch(
            instances, SoloPolicy(), num_agents=1
        ),
    )
    indep = aggregate_diagnostics(
        "Independent N=4",
        SwarmSimulator(latency=lat, communication_enabled=False).run_batch(
            instances, IndependentParallelPolicy(), num_agents=4
        ),
    )
    unorg = aggregate_diagnostics(
        "Unorganized N=4",
        SwarmSimulator(latency=lat, communication_enabled=True).run_batch(
            instances, UnorganizedCommPolicy(seed=3), num_agents=4
        ),
    )
    coord = aggregate_diagnostics(
        "Coordinated N=4",
        SwarmSimulator(latency=lat, communication_enabled=True).run_batch(
            instances, CoordinatedSwarmPolicy(), num_agents=4
        ),
    )

    # Coordinated swarm must decisively beat Solo and Independent Parallel
    assert coord.mean_return > solo.mean_return + 0.35
    assert coord.mean_return > indep.mean_return + 0.50
    # Coordinated swarm must eliminate duplicate reads vs. unorganized swarm
    assert coord.mean_duplicate_read_rate == 0.0
    assert unorg.mean_duplicate_read_rate > 0.25


def test_svg_renderers_produce_valid_svg() -> None:
    inst = generate_instance(seed=11, config=GraphConfig(num_targets=6, hops=3, num_shards=18))
    lat = LatencyConfig(t_max=95.0)
    r = SwarmSimulator(latency=lat, communication_enabled=True).run_episode(
        inst, CoordinatedSwarmPolicy(), num_agents=4
    )
    swim_svg = render_swimlane_svg(r)
    assert swim_svg.startswith("<svg")
    assert swim_svg.endswith("</svg>")
    assert "agent_0" in swim_svg and "agent_3" in swim_svg

    summary = aggregate_diagnostics("Coordinated N=4", [r])
    pareto_svg = render_pareto_svg([summary], t_max=lat.t_max)
    assert pareto_svg.startswith("<svg")
    assert pareto_svg.endswith("</svg>")
    assert "Coordinated N=4" in pareto_svg


def test_ceo_topology_causal_spawning() -> None:
    cfg = GraphConfig(num_targets=6, hops=2, num_shards=12, coupling=1.0)
    inst = generate_instance(seed=21, config=cfg)
    lat = LatencyConfig(t_max=55.0)
    sim = SwarmSimulator(latency=lat, communication_enabled=True, topology="ceo")
    rollout = sim.run_episode(inst, CEOSwarmPolicy(), num_agents=3)

    assert rollout.topology == "ceo"
    assert rollout.spawned_agents == 2
    assert len(rollout.agents) == 3
    # Spawned workers must start strictly after t=0 (causal spawn latency > 0)
    assert rollout.agents[0].spawn_time == 0.0
    assert rollout.agents[1].spawn_time > 0.0
    assert rollout.agents[2].spawn_time >= rollout.agents[1].spawn_time
    for worker in rollout.agents[1:]:
        if worker.turns:
            assert worker.turns[0].start_time >= worker.spawn_time - 1e-6
    assert rollout.anytime_return == pytest.approx(1.0)
