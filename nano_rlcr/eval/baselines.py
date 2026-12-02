"""Honest heuristic policies for validating environment incentives.

Every baseline implements the exact ``BatchPolicy`` interface that Phase 2's
LLM policy will use, and parses *only* the text inside ``req.messages`` (shards
actually read + causally delivered board messages) — never peeking at hidden
environment state.

Comparing these four policies verifies our environment's incentive geometry
before spending GPU hours on RLCR:
1. ``SoloPolicy`` (N=1): sequential scan; hits T_max early.
2. ``IndependentParallelPolicy`` (N>1, no board): disjoint shard partitions,
   zero communication; fails on coupled multi-hop chains because no single
   agent sees all hops.
3. ``UnorganizedCommPolicy`` (N>1, board on, random shard order): communicates
   discoveries but duplicates shard reads — shows the exact coordination gap
   RLCR should close.
4. ``CoordinatedSwarmPolicy`` (N>1, board on, partitioned shards): divides shards,
   broadcasts extracted edges, synthesizes multi-hop chains, and avoids
   duplicate submissions.
"""

from __future__ import annotations

import random
import re
from typing import Dict, List, Optional, Sequence, Set, Tuple

from nano_rlcr.env.simulator import RolloutRequest, RolloutResponse


_FACT_RE = re.compile(
    r"\[FACT\]\s+([A-Za-z0-9_-]+)\s*->\s*([A-Z]+)\s*=\s*([A-Za-z0-9_-]+)\.?"
)
_BOARD_EDGE_RE = re.compile(r"([A-Za-z0-9_-]+)\s*->\s*([A-Za-z0-9_-]+)")
_TARGET_LINE_RE = re.compile(
    r"^\s*(T\d+):\s+Find the final VALUE linked to ([A-Za-z0-9_-]+)\.",
    re.MULTILINE,
)
_SOLVED_HEADER_RE = re.compile(r"solved:\s*\d+/\d+\s*\(([^)]*)\)")
_SHARD_HEADER_RE = re.compile(r"=== Shard (S\d+) ===")


def _parse_belief_state(
    messages: Sequence[Dict[str, str]],
) -> Tuple[Dict[str, str], Dict[str, str], Set[str], Set[str], List[Tuple[str, str]]]:
    """Extract targets, known edges, read shards, solved targets, and latest shard edges."""
    targets: Dict[str, str] = {}
    edges: Dict[str, str] = {}
    read_shards: Set[str] = set()
    solved: Set[str] = set()
    latest_shard_edges: List[Tuple[str, str]] = []

    for msg in messages:
        if msg["role"] != "user":
            continue
        content = msg["content"]

        for tid, anchor in _TARGET_LINE_RE.findall(content):
            targets[tid] = anchor

        for sid in _SHARD_HEADER_RE.findall(content):
            read_shards.add(sid)

        for src, _rel, dst in _FACT_RE.findall(content):
            edges[src] = dst

        if "New board messages:" in content:
            for line in content.splitlines():
                if line.strip().startswith("[agent_"):
                    for src, dst in _BOARD_EDGE_RE.findall(line):
                        edges[src] = dst

        m_solved = _SOLVED_HEADER_RE.search(content)
        if m_solved:
            raw = m_solved.group(1).strip()
            if raw and raw != "none":
                for tok in raw.split(","):
                    t = tok.strip().upper()
                    if t:
                        solved.add(t)

    if messages and messages[-1]["role"] == "user":
        last = messages[-1]["content"]
        if "=== Shard " in last:
            for src, _rel, dst in _FACT_RE.findall(last):
                latest_shard_edges.append((src, dst))

    return targets, edges, read_shards, solved, latest_shard_edges


def _find_solvable_target(
    targets: Dict[str, str],
    edges: Dict[str, str],
    solved: Set[str],
    hops: int,
) -> Optional[Tuple[str, str]]:
    """Return (target_id, final_value) if a full hop-chain is known."""
    for tid in sorted(targets.keys()):
        if tid in solved:
            continue
        cur = targets[tid]
        ok = True
        for _ in range(hops):
            nxt = edges.get(cur)
            if nxt is None:
                ok = False
                break
            cur = nxt
        if ok:
            return tid, cur
    return None


def _contiguous_slice(items: Sequence[str], idx: int, total: int) -> List[str]:
    n = len(items)
    start = (idx * n) // total
    end = ((idx + 1) * n) // total
    return list(items[start:end])


class _BaseHeuristicPolicy:
    """Shared logic for heuristic baselines."""

    def __init__(
        self,
        *,
        use_board: bool,
        partition_shards: bool,
        seed: int = 0,
    ) -> None:
        self.use_board = use_board
        self.partition_shards = partition_shards
        self.seed = seed

    def _plan_shard_order(self, req: RolloutRequest) -> List[str]:
        all_shards = list(req.instance.shard_order)
        if self.partition_shards and req.num_agents > 1:
            return _contiguous_slice(all_shards, req.agent_index, req.num_agents)
        if req.num_agents == 1:
            return all_shards
        rng = random.Random(
            self.seed * 1009 + req.episode_idx * 97 + req.agent_index * 31
        )
        shuffled = list(all_shards)
        rng.shuffle(shuffled)
        return shuffled

    def _act(self, req: RolloutRequest) -> RolloutResponse:
        targets, edges, read_shards, solved, latest_edges = _parse_belief_state(
            req.messages
        )
        hops = req.instance.config.hops
        anchor_set = set(targets.values())

        # Drop obvious distractor Project-* anchors not in the brief; keep all
        # intermediate/leaf edges since teammates may need them to bridge hops.
        useful_new_edges = [
            (s, d)
            for (s, d) in latest_edges
            if (not s.startswith("Project-")) or (s in anchor_set)
        ]

        tool_calls: List[str] = []

        # 1. Broadcast newly discovered edges compactly on the shared board.
        if self.use_board and req.communication_enabled and useful_new_edges:
            summary = "; ".join(f"{s} -> {d}" for s, d in useful_new_edges)
            tool_calls.append(f'<tool name="post_board">{summary}</tool>')

        # 2. Submit any newly solvable target immediately.
        solvable = _find_solvable_target(targets, edges, solved, hops)
        if solvable is not None:
            tid, ans = solvable
            tool_calls.append(f'<tool name="submit" target="{tid}">{ans}</tool>')
            return RolloutResponse(text="\n".join(tool_calls))

        # 3. Read next unread shard in our plan.
        plan = self._plan_shard_order(req)
        next_shard = next((sid for sid in plan if sid not in read_shards), None)
        if next_shard is not None:
            tool_calls.append(f'<tool name="read_shard">{next_shard}</tool>')
            return RolloutResponse(text="\n".join(tool_calls))

        # 4. Flush any pending board post.
        if tool_calls:
            return RolloutResponse(text="\n".join(tool_calls))

        # 5. Wait for teammates' bridge clues if unsolved targets remain.
        if (
            self.use_board
            and req.communication_enabled
            and req.num_agents > 1
            and len(solved) < len(targets)
        ):
            return RolloutResponse(text='<tool name="wait"></tool>')

        return RolloutResponse(text='<tool name="done"></tool>')

    def generate_batch(self, requests: Sequence[RolloutRequest]) -> List[RolloutResponse]:
        return [self._act(req) for req in requests]


class SoloPolicy(_BaseHeuristicPolicy):
    """Single-agent sequential baseline (N=1)."""

    def __init__(self) -> None:
        super().__init__(use_board=False, partition_shards=False)


class IndependentParallelPolicy(_BaseHeuristicPolicy):
    """Parallel agents with disjoint shard ranges but NO communication."""

    def __init__(self) -> None:
        super().__init__(use_board=False, partition_shards=True)


class UnorganizedCommPolicy(_BaseHeuristicPolicy):
    """Communicating agents with NO shard-division plan (random scan order)."""

    def __init__(self, seed: int = 0) -> None:
        super().__init__(use_board=True, partition_shards=False, seed=seed)


class CoordinatedSwarmPolicy(_BaseHeuristicPolicy):
    """Communicating swarm with disjoint shard partitioning + board synthesis."""

    def __init__(self) -> None:
        super().__init__(use_board=True, partition_shards=True)


class CEOSwarmPolicy(CoordinatedSwarmPolicy):
    """Avalon-M1 style CEO baseline: agent_0 spawns specialists, then coordinates."""

    def _act(self, req: RolloutRequest) -> RolloutResponse:
        if req.agent_index == 0 and req.num_agents > 1:
            # Count how many specialists agent_0 has already spawned from history
            spawned = sum(
                m["content"].count("SPAWNED agent_")
                for m in req.messages
                if m["role"] == "user"
            )
            needed = req.num_agents - 1 - spawned
            if needed > 0:
                all_shards = list(req.instance.shard_order)
                calls: List[str] = []
                # Spawn up to 2 specialists per turn with explicit shard slices
                for k in range(min(2, needed)):
                    worker_idx = spawned + 1 + k
                    sl = _contiguous_slice(all_shards, worker_idx, req.num_agents)
                    span = f"{sl[0]}..{sl[-1]}" if sl else "remaining shards"
                    calls.append(
                        f'<tool name="spawn_agent">Scan shards {span}, post findings to board, and submit solved targets.</tool>'
                    )
                return RolloutResponse(text="\n".join(calls))
        return super()._act(req)
