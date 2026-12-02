"""Minimal communication and environment primitives for swarm agents.

Following General Reasoning's design guideline ("keep these primitives simple"),
agents interact using lightweight XML tags:

- ``<tool name="read_shard">S04</tool>``
- ``<tool name="post_board">Project-Kestrel-12 -> SIGMA-42</tool>``
- ``<tool name="send_dm" to="agent_1">Check S12 next</tool>``
- ``<tool name="submit" target="T0">XENON-918</tool>``
- ``<tool name="wait"></tool>``
- ``<tool name="done"></tool>``

The shared ``MessageBoard`` enforces **strict causality**: an agent at logical
time ``t_a`` can only read broadcasts and DMs whose creation timestamp satisfies
``msg.timestamp <= t_a``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Dict, List, Optional


VALID_TOOL_NAMES = frozenset({
    "read_shard",
    "post_board",
    "send_dm",
    "spawn_agent",
    "submit",
    "wait",
    "done",
})


@dataclass(frozen=True)
class Action:
    """A parsed tool invocation from an agent turn."""

    name: str
    content: str = ""
    attrs: Dict[str, str] = field(default_factory=dict)

    @property
    def category(self) -> str:
        if self.name == "read_shard":
            return "env"
        if self.name in ("post_board", "send_dm", "spawn_agent"):
            return "comm"
        if self.name == "submit":
            return "submit"
        return "idle"


_TOOL_PATTERN = re.compile(
    r"<tool\s+([^>]+?)(?:/>|>(.*?)</tool>)",
    re.DOTALL | re.IGNORECASE,
)
_ATTR_PATTERN = re.compile(r'([a-zA-Z_][a-zA-Z0-9_-]*)\s*=\s*"([^"]*)"')


def parse_actions(text: str, max_tools: int = 2) -> List[Action]:
    """Parse up to ``max_tools`` XML tool calls from an agent's output."""
    actions: List[Action] = []
    for match in _TOOL_PATTERN.finditer(text):
        attr_str = match.group(1)
        body = (match.group(2) or "").strip()
        attrs = {k.lower(): v.strip() for k, v in _ATTR_PATTERN.findall(attr_str)}
        name = attrs.pop("name", "").lower()
        if name not in VALID_TOOL_NAMES:
            continue
        actions.append(Action(name=name, content=body, attrs=attrs))
        if len(actions) >= max_tools:
            break
    return actions


def approx_token_count(text: str) -> int:
    """Fast, tokenizer-free token estimate (Phase 2 replaces with exact tokenizer)."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


@dataclass(frozen=True)
class BoardMessage:
    msg_id: int
    sender: str
    content: str
    timestamp: float
    token_count: int


@dataclass(frozen=True)
class DirectMessage:
    msg_id: int
    sender: str
    recipient: str
    content: str
    timestamp: float
    token_count: int


class MessageBoard:
    """Causal shared message board and direct-message inbox."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self._board: List[BoardMessage] = []
        self._dms: List[DirectMessage] = []

    @property
    def board_messages(self) -> List[BoardMessage]:
        return list(self._board)

    @property
    def direct_messages(self) -> List[DirectMessage]:
        return list(self._dms)

    def post(self, sender: str, content: str, timestamp: float) -> Optional[BoardMessage]:
        if not self.enabled:
            return None
        msg = BoardMessage(
            msg_id=len(self._board) + 1,
            sender=sender,
            content=content.strip(),
            timestamp=timestamp,
            token_count=approx_token_count(content),
        )
        self._board.append(msg)
        return msg

    def send_dm(
        self, sender: str, recipient: str, content: str, timestamp: float
    ) -> Optional[DirectMessage]:
        if not self.enabled:
            return None
        msg = DirectMessage(
            msg_id=len(self._dms) + 1,
            sender=sender,
            recipient=recipient,
            content=content.strip(),
            timestamp=timestamp,
            token_count=approx_token_count(content),
        )
        self._dms.append(msg)
        return msg

    def unread_board(
        self, agent_id: str, now: float, after_id: int
    ) -> List[BoardMessage]:
        """Return causally visible board messages with timestamp <= now."""
        if not self.enabled:
            return []
        return [
            m
            for m in self._board
            if m.msg_id > after_id and m.timestamp <= now and m.sender != agent_id
        ]

    def unread_dms(
        self, agent_id: str, now: float, after_id: int
    ) -> List[DirectMessage]:
        """Return causally visible DMs to agent_id with timestamp <= now."""
        if not self.enabled:
            return []
        return [
            m
            for m in self._dms
            if m.msg_id > after_id and m.timestamp <= now and m.recipient == agent_id
        ]

    def total_comm_tokens(self) -> int:
        return sum(m.token_count for m in self._board) + sum(
            m.token_count for m in self._dms
        )


def format_tools_prompt(
    agent_id: str,
    peer_ids: List[str],
    t_max: float,
    communication_enabled: bool = True,
    can_spawn: bool = False,
    max_agents: Optional[int] = None,
) -> str:
    """Build the system prompt describing available swarm primitives."""
    peers_str = ", ".join(peer_ids) if peer_ids else ("none yet (you can spawn teammates)" if can_spawn else "none (solo)")
    total_agents = max_agents if max_agents is not None else (len(peer_ids) + 1)
    role_desc = (
        f"You are {agent_id} (CEO, can spawn up to {max(0, total_agents - 1)} specialists)"
        if can_spawn
        else f"You are {agent_id} (1 of {total_agents} agents)"
    )
    lines = [
        f"{role_desc} in a research swarm solving multi-hop target questions before deadline T_max={t_max:.0f}s.",
        f"Teammates: {peers_str}.",
        "You may emit brief reasoning followed by 1 or 2 tool calls per turn (at most 1 read_shard per turn):",
        '  <tool name="read_shard">S00</tool>               Read a shard (+6s latency)',
        '  <tool name="submit" target="T0">VALUE</tool>     Submit answer for a target (+1s)',
    ]
    if can_spawn:
        lines.append(
            '  <tool name="spawn_agent">brief</tool>            Hire a specialist teammate with an assignment (+2s)'
        )
    if communication_enabled and (peer_ids or can_spawn):
        lines.extend([
            '  <tool name="post_board">fact or plan</tool>      Broadcast to all teammates (+1s)',
            '  <tool name="send_dm" to="agent_1">msg</tool>     Direct message a teammate (+1s)',
            '  <tool name="wait"></tool>                        Wait +5s for teammate updates',
        ])
    lines.append('  <tool name="done"></tool>                        Stop when finished')
    lines.append(
        "Team reward is the fraction of targets solved before T_max. Avoid duplicating teammate work."
    )
    lines.append(
        "Keep responses concise: output 1 or 2 <tool ...> tags (never more than 1 read_shard) and stop."
    )
    return "\n".join(lines)
