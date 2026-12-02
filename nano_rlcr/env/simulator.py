"""Event-driven causal logical-clock simulator for RLCR swarm rollouts.

Key design choices:
-------------------
1. **Derived latency (logical clock)**:
   Each agent ``a`` maintains its own clock ``t_a`` initialized to ``0.0``.
   Generating ``L`` tokens advances ``t_a += L / tokens_per_sec``. Tool calls
   add deterministic environment latency (e.g. ``+6s`` for ``read_shard``).
   The simulator always advances the active agent with the *minimum* clock
   ``t_a``, ensuring causal message delivery without waiting real wall-clock
   seconds.

2. **Batch-native policy interface**:
   ``SwarmSimulator.run_batch(...)`` steps ``B * G`` episodes simultaneously and
   gathers all ready agent turns into a single ``policy.generate_batch(...)``
   call, ready for batched vLLM / PyTorch inference on GH200 GPUs in Phase 2.

3. **RLCR reward & flat collective advantage**:
   Implements all three incentive regimes discussed in General Reasoning's post:
   - ``time_cap`` (Avalon-M1 default): ``R = anytime_return(T_max)``
   - ``latency_penalty``: ``R = R_task - beta * p_bar(q) * (T / T_max)``
   - ``no_pressure`` (ablation): large ``T_max`` with ``R = R_task``
   And computes the flat group-relative collective advantage ``A_i`` applied
   uniformly to every assistant token of every agent in rollout ``i``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Dict, List, Optional, Protocol, Sequence, Tuple

from nano_rlcr.env.primitives import (
    Action,
    MessageBoard,
    approx_token_count,
    format_tools_prompt,
    parse_actions,
)
from nano_rlcr.env.research_graph import EpisodeState, ResearchGraphInstance


@dataclass(frozen=True)
class LatencyConfig:
    """Logical-clock latency parameters (in derived seconds)."""

    t_max: float = 120.0
    tokens_per_sec: float = 50.0
    read_shard_sec: float = 6.0
    post_board_sec: float = 1.0
    send_dm_sec: float = 1.0
    spawn_agent_sec: float = 2.0
    submit_sec: float = 1.0
    wait_sec: float = 5.0
    invalid_action_sec: float = 2.0
    max_turns_per_agent: int = 40
    max_tools_per_turn: int = 2


@dataclass(frozen=True)
class RewardConfig:
    """Incentive regime for scoring a group of rollouts on the same task."""

    mode: str = "time_cap"  # "time_cap" | "latency_penalty" | "no_pressure"
    latency_beta: float = 0.25
    normalize_std: bool = True

    def __post_init__(self) -> None:
        if self.mode not in ("time_cap", "latency_penalty", "no_pressure"):
            raise ValueError(f"Unknown reward mode: {self.mode}")


@dataclass
class AgentTurn:
    """Recorded single turn for one agent (used for RLCR loss masking & plots)."""

    agent_id: str
    turn_idx: int
    start_time: float
    end_time: float
    observation: str
    raw_output: str
    actions: List[Action]
    tool_results: List[str]
    gen_tokens: int
    primary_category: str  # "env" | "comm" | "submit" | "idle" | "invalid"
    solved_targets_in_turn: List[str] = field(default_factory=list)


@dataclass
class AgentState:
    """Per-agent state inside an active swarm rollout."""

    agent_id: str
    agent_index: int
    num_agents: int
    clock: float = 0.0
    spawn_time: float = 0.0
    can_spawn: bool = False
    done: bool = False
    last_board_id: int = 0
    last_dm_id: int = 0
    messages: List[Dict[str, str]] = field(default_factory=list)
    turns: List[AgentTurn] = field(default_factory=list)
    total_gen_tokens: int = 0
    env_action_tokens: int = 0
    comm_action_tokens: int = 0

    def is_active(self, latency: LatencyConfig) -> bool:
        return (
            not self.done
            and self.clock < latency.t_max
            and len(self.turns) < latency.max_turns_per_agent
        )


@dataclass
class RolloutRequest:
    """One agent turn ready for batched policy generation."""

    episode_idx: int
    agent_id: str
    agent_index: int
    num_agents: int
    clock: float
    t_max: float
    messages: List[Dict[str, str]]
    instance: ResearchGraphInstance
    communication_enabled: bool


@dataclass
class RolloutResponse:
    """Policy output for a single RolloutRequest."""

    text: str
    token_count: Optional[int] = None


class BatchPolicy(Protocol):
    """Interface shared by heuristic baselines (Phase 1) and LLM policies (Phase 2)."""

    def generate_batch(self, requests: Sequence[RolloutRequest]) -> List[RolloutResponse]:
        ...


@dataclass
class SwarmRollout:
    """Completed multi-agent rollout with full causal traces and summary metrics."""

    instance: ResearchGraphInstance
    num_agents: int
    latency_config: LatencyConfig
    communication_enabled: bool
    episode: EpisodeState
    board: MessageBoard
    agents: List[AgentState]
    elapsed_time: float
    anytime_return: float
    topology: str = "peers"
    spawned_agents: int = 0
    reward: float = 0.0
    advantage: float = 0.0

    @property
    def total_gen_tokens(self) -> int:
        return sum(a.total_gen_tokens for a in self.agents)

    @property
    def total_env_tokens(self) -> int:
        return sum(a.env_action_tokens for a in self.agents)

    @property
    def total_comm_tokens(self) -> int:
        return sum(a.comm_action_tokens for a in self.agents)

    def all_turns_chronological(self) -> List[AgentTurn]:
        turns = [t for a in self.agents for t in a.turns]
        turns.sort(key=lambda t: (t.start_time, t.agent_id, t.turn_idx))
        return turns


class SwarmSimulator:
    """Runs single or batched multi-agent swarm rollouts on a causal clock."""

    def __init__(
        self,
        latency: Optional[LatencyConfig] = None,
        communication_enabled: bool = True,
        topology: str = "peers",
    ) -> None:
        if topology not in ("peers", "ceo"):
            raise ValueError(f"Unknown topology: {topology} (expected 'peers' or 'ceo')")
        self.latency = latency or LatencyConfig()
        self.communication_enabled = communication_enabled
        self.topology = topology

    def run_episode(
        self,
        instance: ResearchGraphInstance,
        policy: BatchPolicy,
        num_agents: int,
    ) -> SwarmRollout:
        return self.run_batch([instance], policy, num_agents=num_agents)[0]

    def run_batch(
        self,
        instances: Sequence[ResearchGraphInstance],
        policy: BatchPolicy,
        num_agents: int,
    ) -> List[SwarmRollout]:
        if num_agents < 1:
            raise ValueError("num_agents must be >= 1")

        episodes = [EpisodeState(instance=inst) for inst in instances]
        boards = [MessageBoard(enabled=self.communication_enabled) for _ in instances]
        agent_groups: List[List[AgentState]] = []

        for ep in episodes:
            brief = ep.instance.render_brief()
            group: List[AgentState] = []
            if self.topology == "ceo" and num_agents > 1:
                sys_prompt = format_tools_prompt(
                    agent_id="agent_0",
                    peer_ids=[],
                    t_max=self.latency.t_max,
                    communication_enabled=self.communication_enabled,
                    can_spawn=True,
                    max_agents=num_agents,
                )
                group.append(
                    AgentState(
                        agent_id="agent_0",
                        agent_index=0,
                        num_agents=num_agents,
                        can_spawn=True,
                        messages=[
                            {"role": "system", "content": sys_prompt},
                            {"role": "user", "content": brief},
                        ],
                    )
                )
            else:
                peer_names = [f"agent_{i}" for i in range(num_agents)]
                for idx, aid in enumerate(peer_names):
                    peers = [p for p in peer_names if p != aid]
                    sys_prompt = format_tools_prompt(
                        agent_id=aid,
                        peer_ids=peers,
                        t_max=self.latency.t_max,
                        communication_enabled=self.communication_enabled,
                        can_spawn=False,
                        max_agents=num_agents,
                    )
                    group.append(
                        AgentState(
                            agent_id=aid,
                            agent_index=idx,
                            num_agents=num_agents,
                            messages=[
                                {"role": "system", "content": sys_prompt},
                                {"role": "user", "content": brief},
                            ],
                        )
                    )
            agent_groups.append(group)

        # Event-driven loop: in each step, select all active agents within a
        # causal concurrency window of the earliest clock in each episode
        # (since no message/submit can arrive faster than min tool latency),
        # and batch them into one GPU policy call.
        min_msg_latency = min(
            self.latency.post_board_sec,
            self.latency.send_dm_sec,
            self.latency.submit_sec,
        )
        causal_window = max(0.0, 0.5 * min_msg_latency)

        while True:
            requests: List[RolloutRequest] = []
            pending: List[Tuple[int, AgentState, str]] = []

            for ep_idx, (ep, board, group) in enumerate(
                zip(episodes, boards, agent_groups)
            ):
                if ep.all_solved:
                    continue
                active = [a for a in group if a.is_active(self.latency)]
                if not active:
                    continue
                min_clock = min(a.clock for a in active)
                ready_agents = [
                    a for a in active if a.clock <= min_clock + causal_window
                ]
                ready_agents.sort(key=lambda a: (a.clock, a.agent_index))

                for agent in ready_agents:
                    obs = self._build_turn_observation(agent, ep, board)
                    if len(agent.turns) > 0:
                        agent.messages.append({"role": "user", "content": obs})
                    else:
                        obs = (
                            agent.messages[-1]["content"]
                            + f"\n\n[t={agent.clock:.1f}s / {self.latency.t_max:.1f}s]"
                        )
                        agent.messages[-1]["content"] = obs

                    pending.append((ep_idx, agent, obs))
                    requests.append(
                        RolloutRequest(
                            episode_idx=ep_idx,
                            agent_id=agent.agent_id,
                            agent_index=agent.agent_index,
                            num_agents=num_agents,
                            clock=agent.clock,
                            t_max=self.latency.t_max,
                            messages=list(agent.messages),
                            instance=ep.instance,
                            communication_enabled=self.communication_enabled,
                        )
                    )

            if not requests:
                break

            responses = policy.generate_batch(requests)
            if len(responses) != len(requests):
                raise RuntimeError(
                    f"Policy returned {len(responses)} responses for {len(requests)} requests"
                )

            for (ep_idx, agent, obs), resp in zip(pending, responses):
                self._apply_turn(
                    episode=episodes[ep_idx],
                    board=boards[ep_idx],
                    agent=agent,
                    group=agent_groups[ep_idx],
                    max_agents=num_agents,
                    observation=obs,
                    response=resp,
                )

        rollouts: List[SwarmRollout] = []
        for inst, ep, board, group in zip(instances, episodes, boards, agent_groups):
            comp_time = ep.completion_time()
            if comp_time is not None:
                elapsed = min(comp_time, self.latency.t_max)
            else:
                elapsed = min(
                    max((a.clock for a in group), default=0.0),
                    self.latency.t_max,
                )
            ret = ep.anytime_return(at_time=self.latency.t_max)
            spawned = max(0, len(group) - 1) if self.topology == "ceo" else 0
            rollouts.append(
                SwarmRollout(
                    instance=inst,
                    num_agents=len(group),
                    latency_config=self.latency,
                    communication_enabled=self.communication_enabled,
                    episode=ep,
                    board=board,
                    agents=group,
                    elapsed_time=elapsed,
                    anytime_return=ret,
                    topology=self.topology,
                    spawned_agents=spawned,
                    reward=ret,
                )
            )
        return rollouts

    def _build_turn_observation(
        self, agent: AgentState, ep: EpisodeState, board: MessageBoard
    ) -> str:
        """Assemble causally visible board/DM updates and last tool feedback."""
        parts: List[str] = []
        if agent.turns:
            prev = agent.turns[-1]
            if prev.tool_results:
                parts.append("Tool results:\n" + "\n".join(prev.tool_results))

        new_board = board.unread_board(agent.agent_id, agent.clock, agent.last_board_id)
        if new_board:
            agent.last_board_id = new_board[-1].msg_id
            lines = ["New board messages:"]
            for m in new_board:
                lines.append(f"  [{m.sender} @ t={m.timestamp:.1f}s] {m.content}")
            parts.append("\n".join(lines))

        new_dms = board.unread_dms(agent.agent_id, agent.clock, agent.last_dm_id)
        if new_dms:
            agent.last_dm_id = new_dms[-1].msg_id
            lines = ["New direct messages:"]
            for m in new_dms:
                lines.append(f"  [DM from {m.sender} @ t={m.timestamp:.1f}s] {m.content}")
            parts.append("\n".join(lines))

        solved = sorted(ep.solved_targets.keys())
        solved_str = ", ".join(solved) if solved else "none"
        parts.append(
            f"[t={agent.clock:.1f}s / {self.latency.t_max:.1f}s | "
            f"solved: {len(solved)}/{len(ep.instance.targets)} ({solved_str})]"
        )
        return "\n\n".join(parts)

    def _apply_turn(
        self,
        episode: EpisodeState,
        board: MessageBoard,
        agent: AgentState,
        group: List[AgentState],
        max_agents: int,
        observation: str,
        response: RolloutResponse,
    ) -> None:
        start_time = agent.clock
        gen_tokens = (
            response.token_count
            if response.token_count is not None
            else approx_token_count(response.text)
        )
        gen_sec = gen_tokens / max(self.latency.tokens_per_sec, 1e-6)
        actions = parse_actions(response.text, max_tools=self.latency.max_tools_per_turn)

        agent.messages.append({"role": "assistant", "content": response.text})
        agent.total_gen_tokens += gen_tokens

        tool_results: List[str] = []
        solved_this_turn: List[str] = []
        tool_sec = 0.0
        saw_read_shard = False
        categories: List[str] = []

        if not actions:
            tool_sec += self.latency.invalid_action_sec
            tool_results.append("ERROR: No valid <tool ...> call found in response.")
            primary_cat = "invalid"
        else:
            # First advance clock by generation latency; each tool then adds its
            # own latency sequentially within the turn.
            cur_time = start_time + gen_sec
            for act in actions:
                if act.name == "read_shard":
                    if saw_read_shard:
                        tool_results.append(
                            "ERROR: At most 1 read_shard allowed per turn."
                        )
                        continue
                    saw_read_shard = True
                    cur_time += self.latency.read_shard_sec
                    tool_sec += self.latency.read_shard_sec
                    if cur_time <= self.latency.t_max:
                        _, res = episode.read_shard(agent.agent_id, act.content, cur_time)
                        tool_results.append(res)
                    else:
                        tool_results.append("TIMEOUT: read_shard exceeded T_max.")
                    categories.append("env")

                elif act.name == "post_board":
                    cur_time += self.latency.post_board_sec
                    tool_sec += self.latency.post_board_sec
                    if not self.communication_enabled:
                        tool_results.append("DISABLED: Message board is disabled.")
                    elif cur_time <= self.latency.t_max:
                        msg = board.post(agent.agent_id, act.content, cur_time)
                        tool_results.append(
                            f"POSTED board #{msg.msg_id} at t={cur_time:.1f}s."
                            if msg
                            else "DISABLED: Message board is disabled."
                        )
                    else:
                        tool_results.append("TIMEOUT: post_board exceeded T_max.")
                    categories.append("comm")

                elif act.name == "send_dm":
                    cur_time += self.latency.send_dm_sec
                    tool_sec += self.latency.send_dm_sec
                    recipient = act.attrs.get("to", "")
                    if not self.communication_enabled:
                        tool_results.append("DISABLED: Direct messaging is disabled.")
                    elif not recipient:
                        tool_results.append("ERROR: send_dm requires to=\"agent_X\".")
                    elif cur_time <= self.latency.t_max:
                        msg = board.send_dm(agent.agent_id, recipient, act.content, cur_time)
                        tool_results.append(
                            f"SENT DM #{msg.msg_id} to {recipient} at t={cur_time:.1f}s."
                            if msg
                            else "DISABLED: Direct messaging is disabled."
                        )
                    else:
                        tool_results.append("TIMEOUT: send_dm exceeded T_max.")
                    categories.append("comm")

                elif act.name == "spawn_agent":
                    cur_time += self.latency.spawn_agent_sec
                    tool_sec += self.latency.spawn_agent_sec
                    if not agent.can_spawn:
                        tool_results.append("ERROR: Only the CEO (agent_0) can spawn_agent.")
                    elif len(group) >= max_agents:
                        tool_results.append(
                            f"LIMIT: Already at max team size ({max_agents} agents)."
                        )
                    elif cur_time >= self.latency.t_max:
                        tool_results.append("TIMEOUT: spawn_agent exceeded T_max.")
                    else:
                        new_idx = len(group)
                        new_id = f"agent_{new_idx}"
                        peers = [a.agent_id for a in group]
                        sys_prompt = format_tools_prompt(
                            agent_id=new_id,
                            peer_ids=peers,
                            t_max=self.latency.t_max,
                            communication_enabled=self.communication_enabled,
                            can_spawn=False,
                            max_agents=max_agents,
                        )
                        assignment = act.content.strip() or "Help solve the research graph."
                        user_intro = (
                            f"{episode.instance.render_brief()}\n\n"
                            f"Assignment from {agent.agent_id} (CEO @ t={cur_time:.1f}s): {assignment}"
                        )
                        group.append(
                            AgentState(
                                agent_id=new_id,
                                agent_index=new_idx,
                                num_agents=max_agents,
                                clock=cur_time,
                                spawn_time=cur_time,
                                can_spawn=False,
                                messages=[
                                    {"role": "system", "content": sys_prompt},
                                    {"role": "user", "content": user_intro},
                                ],
                            )
                        )
                        tool_results.append(
                            f"SPAWNED {new_id} at t={cur_time:.1f}s ({len(group)}/{max_agents} active)."
                        )
                    categories.append("comm")

                elif act.name == "submit":
                    cur_time += self.latency.submit_sec
                    tool_sec += self.latency.submit_sec
                    target_id = act.attrs.get("target", "")
                    if not target_id:
                        tool_results.append("ERROR: submit requires target=\"T0\".")
                    elif cur_time <= self.latency.t_max:
                        was_solved = target_id.strip().upper() in episode.solved_targets
                        ok, res = episode.submit_answer(
                            agent.agent_id, target_id, act.content, cur_time
                        )
                        tool_results.append(res)
                        if ok and not was_solved and target_id.strip().upper() in episode.solved_targets:
                            solved_this_turn.append(target_id.strip().upper())
                    else:
                        tool_results.append("TIMEOUT: submit exceeded T_max.")
                    categories.append("submit")

                elif act.name == "wait":
                    cur_time += self.latency.wait_sec
                    tool_sec += self.latency.wait_sec
                    tool_results.append(f"WAITED +{self.latency.wait_sec:.1f}s.")
                    categories.append("idle")

                elif act.name == "done":
                    agent.done = True
                    tool_results.append("DONE: Agent marked complete.")
                    categories.append("idle")

            # Classify primary category for "useful work" vs "communication" metrics
            if "submit" in categories:
                primary_cat = "submit"
            elif "env" in categories:
                primary_cat = "env"
            elif "comm" in categories:
                primary_cat = "comm"
            else:
                primary_cat = "idle"

        end_time = start_time + gen_sec + tool_sec
        agent.clock = end_time

        if primary_cat in ("env", "submit"):
            agent.env_action_tokens += gen_tokens
        elif primary_cat == "comm":
            agent.comm_action_tokens += gen_tokens

        agent.turns.append(
            AgentTurn(
                agent_id=agent.agent_id,
                turn_idx=len(agent.turns),
                start_time=start_time,
                end_time=end_time,
                observation=observation,
                raw_output=response.text,
                actions=actions,
                tool_results=tool_results,
                gen_tokens=gen_tokens,
                primary_category=primary_cat,
                solved_targets_in_turn=solved_this_turn,
            )
        )


def compute_rollout_rewards(
    group_rollouts: Sequence[SwarmRollout],
    reward_config: Optional[RewardConfig] = None,
) -> List[float]:
    """Compute scalar collective returns for a group of rollouts on one task.

    Implements:
    - ``time_cap`` (Avalon-M1): ``R(tau) = R_task(T_max)``
    - ``latency_penalty``: ``R(tau) = R_task(tau) - beta * p_bar(q) * (T(tau) / T_max)``
    - ``no_pressure``: ``R(tau) = R_task(tau)``
    """
    cfg = reward_config or RewardConfig()
    if not group_rollouts:
        return []

    task_returns = [r.anytime_return for r in group_rollouts]
    if cfg.mode in ("time_cap", "no_pressure"):
        rewards = list(task_returns)
    else:
        p_bar = sum(task_returns) / len(task_returns)
        rewards = []
        for r, r_task in zip(group_rollouts, task_returns):
            t_ratio = min(r.elapsed_time / max(r.latency_config.t_max, 1e-6), 1.0)
            rewards.append(r_task - cfg.latency_beta * p_bar * t_ratio)

    for r, rew in zip(group_rollouts, rewards):
        r.reward = rew
    return rewards


def compute_rlcr_advantages(
    group_rollouts: Sequence[SwarmRollout],
    reward_config: Optional[RewardConfig] = None,
    eps: float = 1e-6,
) -> List[float]:
    """Compute flat collective group-relative advantage (GRPO / RLCR).

    Every agent and every generated token inside rollout ``i`` receives the exact
    same scalar advantage ``A_i``, with no temporal discounting (``gamma = 1``).
    """
    cfg = reward_config or RewardConfig()
    rewards = compute_rollout_rewards(group_rollouts, cfg)
    if not rewards:
        return []

    mean_r = sum(rewards) / len(rewards)
    if cfg.normalize_std:
        var_r = sum((x - mean_r) ** 2 for x in rewards) / len(rewards)
        std_r = math.sqrt(var_r)
        if std_r < eps:
            advantages = [0.0 for _ in rewards]
        else:
            advantages = [(x - mean_r) / (std_r + eps) for x in rewards]
    else:
        # Dr. GRPO style: mean-centered without std division
        advantages = [x - mean_r for x in rewards]

    for r, adv in zip(group_rollouts, advantages):
        r.advantage = adv
    return advantages
