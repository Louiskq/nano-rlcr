"""Procedural multi-hop research graph environment with anytime return.

Why this environment exists:
----------------------------
To make collective inference-time scaling emerge under RLCR, an environment needs
two structural properties (see https://www.gr.inc/blog/how-to-train-a-swarm):

1. **Anytime return**: We can halt a swarm rollout at any wall-clock / derived
   time cap ``T_max`` and score intermediate progress (here, the fraction of
   target questions solved by ``T_max``).
2. **Imperfect parallelizability**:
   - A single agent reading shards sequentially hits ``T_max`` before solving
     everything.
   - Independent parallel agents without communication *also* fail when
     ``coupling`` is high, because each target's multi-hop reasoning chain is
     spread across shards in different partitions.
   - A communicating swarm can partition the shard space, broadcast discovered
     edges on the shared board, synthesize multi-hop chains, and solve targets
     far faster than a solo agent.

Setting ``coupling=0.0`` places all hops of each target in the same shard so you
can ablate the value of communication directly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import random
from typing import Dict, List, Optional, Set, Tuple


_PROJECT_NAMES = [
    "Kestrel", "Helios", "Valkyrie", "Boreal", "Cinder", "Nautilus",
    "Solstice", "Orion", "Aegis", "Tempest", "Zephyr", "Meridian",
    "Halcyon", "Obsidian", "Polaris", "Equinox", "Atlas", "Vesper",
    "Catalyst", "Mirage", "Aether", "Cobalt", "Apex", "Beacon",
    "Nomad", "Sable", "Nimbus", "Pyrite", "Quasar", "Runic",
    "Stratos", "Talon", "Umbra", "Vertex", "Warden", "Zenith",
]

_CODE_PREFIXES = [
    "ALPHA", "BETA", "GAMMA", "DELTA", "EPSILON", "SIGMA", "OMEGA",
    "KAPPA", "LAMBDA", "THETA", "ZETA", "RHO", "TAU", "PHI", "PSI",
    "NOVA", "PULSE", "FLUX", "ARC", "CORE", "NODE", "LINK", "GRID",
]

_SITE_PREFIXES = [
    "Vault", "Sector", "Bay", "Lab", "Dock", "Wing", "Node", "Tower",
    "Depot", "Hub", "Deck", "Station", "Bunker", "Wing", "Chamber",
]

_VALUE_PREFIXES = [
    "XENON", "ARGON", "KRYPTON", "RADON", "NEON", "BORON", "CARBON",
    "COBALT", "NICKEL", "TITAN", "QUARTZ", "BERYL", "TOPAZ", "ONYX",
    "AMBER", "PRISM", "SHARD", "FERRITE", "SILICA", "LITHIUM",
]


@dataclass(frozen=True)
class GraphConfig:
    """Configuration for generating a multi-hop research graph instance."""

    num_targets: int = 8
    hops: int = 3
    num_shards: int = 24
    coupling: float = 1.0
    distractors_per_shard: int = 2

    def __post_init__(self) -> None:
        if self.num_targets < 1:
            raise ValueError("num_targets must be >= 1")
        if self.hops < 1 or self.hops > 4:
            raise ValueError("hops must be between 1 and 4")
        if self.num_shards < self.hops:
            raise ValueError("num_shards must be >= hops")
        if not (0.0 <= self.coupling <= 1.0):
            raise ValueError("coupling must be in [0.0, 1.0]")
        if self.distractors_per_shard < 0:
            raise ValueError("distractors_per_shard must be >= 0")


@dataclass(frozen=True)
class ClueRecord:
    """A single directed fact stored inside a shard."""

    shard_id: str
    hop_index: int
    src: str
    relation: str
    dst: str
    text: str
    is_distractor: bool = False


@dataclass(frozen=True)
class TargetQuestion:
    """A multi-hop target question with a unique exact answer."""

    target_id: str
    anchor: str
    answer: str
    chain: Tuple[str, ...]
    shard_ids: Tuple[str, ...]
    prompt: str


@dataclass(frozen=True)
class ResearchGraphInstance:
    """Immutable procedural problem instance."""

    seed: int
    config: GraphConfig
    targets: Tuple[TargetQuestion, ...]
    shards: Dict[str, Tuple[ClueRecord, ...]]
    shard_order: Tuple[str, ...]

    def target_by_id(self, target_id: str) -> Optional[TargetQuestion]:
        tid = target_id.strip().upper()
        for t in self.targets:
            if t.target_id == tid:
                return t
        return None

    def render_shard(self, shard_id: str) -> Optional[str]:
        sid = shard_id.strip().upper()
        records = self.shards.get(sid)
        if records is None:
            return None
        lines = [f"=== Shard {sid} ==="]
        for rec in records:
            lines.append(f"- {rec.text}")
        return "\n".join(lines)

    def render_brief(self) -> str:
        """Render the shared task brief shown to every agent at t=0."""
        lines = [
            f"Research Graph Brief (seed={self.seed})",
            f"Available shards ({len(self.shard_order)}): {self.shard_order[0]} .. {self.shard_order[-1]}",
            f"Each target requires following a {self.config.hops}-hop chain across shards to find its final VALUE.",
            "",
            "Targets to solve:",
        ]
        for t in self.targets:
            lines.append(f"  {t.target_id}: {t.prompt}")
        return "\n".join(lines)


def _format_edge(hop_index: int, total_hops: int, src: str, dst: str) -> Tuple[str, str]:
    """Return (relation_label, natural_text) for a directed hop edge."""
    if hop_index == total_hops - 1:
        relation = "VALUE"
        return relation, f"[FACT] {src} -> VALUE = {dst}."
    if hop_index == 0:
        relation = "CODE"
        return relation, f"[FACT] {src} -> CODE = {dst}."
    if hop_index == 1:
        relation = "SITE"
        return relation, f"[FACT] {src} -> SITE = {dst}."
    relation = "LINK"
    return relation, f"[FACT] {src} -> LINK = {dst}."


def _sample_unique(
    rng: random.Random,
    pool: List[str],
    used: Set[str],
    fmt_fn,
) -> str:
    for _ in range(10_000):
        base = rng.choice(pool)
        candidate = fmt_fn(base, rng)
        if candidate not in used:
            used.add(candidate)
            return candidate
    raise RuntimeError("Exhausted unique token pool while generating instance")


def generate_instance(seed: int, config: Optional[GraphConfig] = None) -> ResearchGraphInstance:
    """Deterministically generate a multi-hop research graph problem."""
    cfg = config or GraphConfig()
    rng = random.Random(seed)

    shard_ids = [f"S{i:02d}" for i in range(cfg.num_shards)]
    shard_buckets: Dict[str, List[ClueRecord]] = {sid: [] for sid in shard_ids}

    # Partition shuffled shards into `hops` disjoint bands so coupled chains
    # always span distinct shards while allowing smooth anytime progress during
    # sequential scans (avoiding zero-reward cliffs in early RLCR training).
    shuffled_shards = list(shard_ids)
    rng.shuffle(shuffled_shards)
    band_size = cfg.num_shards / cfg.hops
    bands: List[List[str]] = []
    for h in range(cfg.hops):
        start = int(round(h * band_size))
        end = int(round((h + 1) * band_size))
        band = shuffled_shards[start:end] or [shuffled_shards[h % cfg.num_shards]]
        bands.append(band)

    used_nodes: Set[str] = set()
    targets: List[TargetQuestion] = []

    for m in range(cfg.num_targets):
        anchor = _sample_unique(
            rng, _PROJECT_NAMES, used_nodes, lambda b, r: f"Project-{b}-{r.randint(10, 99)}"
        )
        chain: List[str] = [anchor]
        for h in range(cfg.hops):
            if h == cfg.hops - 1:
                nxt = _sample_unique(
                    rng, _VALUE_PREFIXES, used_nodes, lambda b, r: f"{b}-{r.randint(100, 999)}"
                )
            elif h == 0:
                nxt = _sample_unique(
                    rng, _CODE_PREFIXES, used_nodes, lambda b, r: f"{b}-{r.randint(10, 99)}"
                )
            elif h == 1:
                nxt = _sample_unique(
                    rng, _SITE_PREFIXES, used_nodes, lambda b, r: f"{b}-{r.randint(1, 9)}{rng.choice('ABCDEF')}"
                )
            else:
                nxt = _sample_unique(
                    rng, _CODE_PREFIXES, used_nodes, lambda b, r: f"RELAY-{b}-{r.randint(10, 99)}"
                )
            chain.append(nxt)

        # Decide shard placement for each hop in this chain
        base_shard = rng.choice(bands[0])
        chosen_shards: List[str] = []
        for h in range(cfg.hops):
            if h == 0:
                sid = base_shard
            elif rng.random() < cfg.coupling:
                sid = rng.choice(bands[h])
            else:
                sid = base_shard
            chosen_shards.append(sid)

            rel, text = _format_edge(h, cfg.hops, chain[h], chain[h + 1])
            shard_buckets[sid].append(
                ClueRecord(
                    shard_id=sid,
                    hop_index=h,
                    src=chain[h],
                    relation=rel,
                    dst=chain[h + 1],
                    text=text,
                    is_distractor=False,
                )
            )

        tid = f"T{m}"
        targets.append(
            TargetQuestion(
                target_id=tid,
                anchor=anchor,
                answer=chain[-1],
                chain=tuple(chain),
                shard_ids=tuple(chosen_shards),
                prompt=f"Find the final VALUE linked to {anchor}.",
            )
        )

    # Add realistic distractor records (indistinguishable in format from real
    # clues, but disconnected from the target anchors) so shards contain noise.
    for sid in shard_ids:
        for _ in range(cfg.distractors_per_shard):
            hop_idx = rng.randrange(cfg.hops)
            if hop_idx == 0:
                src = _sample_unique(
                    rng, _PROJECT_NAMES, used_nodes, lambda b, r: f"Project-{b}-{r.randint(10, 99)}"
                )
                dst = _sample_unique(
                    rng, _CODE_PREFIXES, used_nodes, lambda b, r: f"{b}-{r.randint(10, 99)}"
                )
            elif hop_idx == cfg.hops - 1:
                src = _sample_unique(
                    rng, _SITE_PREFIXES, used_nodes, lambda b, r: f"{b}-{r.randint(1, 9)}{rng.choice('ABCDEF')}"
                )
                dst = _sample_unique(
                    rng, _VALUE_PREFIXES, used_nodes, lambda b, r: f"{b}-{r.randint(100, 999)}"
                )
            else:
                src = _sample_unique(
                    rng, _CODE_PREFIXES, used_nodes, lambda b, r: f"{b}-{r.randint(10, 99)}"
                )
                dst = _sample_unique(
                    rng, _SITE_PREFIXES, used_nodes, lambda b, r: f"{b}-{r.randint(1, 9)}{rng.choice('ABCDEF')}"
                )
            rel, text = _format_edge(hop_idx, cfg.hops, src, dst)
            shard_buckets[sid].append(
                ClueRecord(
                    shard_id=sid,
                    hop_index=hop_idx,
                    src=src,
                    relation=rel,
                    dst=dst,
                    text=text,
                    is_distractor=True,
                )
            )
        rng.shuffle(shard_buckets[sid])

    return ResearchGraphInstance(
        seed=seed,
        config=cfg,
        targets=tuple(targets),
        shards={sid: tuple(recs) for sid, recs in shard_buckets.items()},
        shard_order=tuple(shard_ids),
    )


@dataclass
class SubmissionRecord:
    target_id: str
    answer: str
    correct: bool
    duplicate: bool
    timestamp: float
    agent_id: str


@dataclass
class EpisodeState:
    """Mutable environment state tracking anytime progress and work metrics."""

    instance: ResearchGraphInstance
    solved_targets: Dict[str, Tuple[str, float, str]] = field(default_factory=dict)
    read_shards_by_agent: Dict[str, List[Tuple[str, float]]] = field(default_factory=dict)
    unique_shards_read: Set[str] = field(default_factory=set)
    total_shard_reads: int = 0
    duplicate_shard_reads: int = 0
    submissions: List[SubmissionRecord] = field(default_factory=list)

    def read_shard(self, agent_id: str, shard_id: str, timestamp: float) -> Tuple[bool, str]:
        sid = shard_id.strip().upper()
        rendered = self.instance.render_shard(sid)
        if rendered is None:
            return False, f"ERROR: Unknown shard '{shard_id}'. Valid range: {self.instance.shard_order[0]}..{self.instance.shard_order[-1]}."
        self.total_shard_reads += 1
        if sid in self.unique_shards_read:
            self.duplicate_shard_reads += 1
        else:
            self.unique_shards_read.add(sid)
        self.read_shards_by_agent.setdefault(agent_id, []).append((sid, timestamp))
        return True, rendered

    def submit_answer(
        self, agent_id: str, target_id: str, answer: str, timestamp: float
    ) -> Tuple[bool, str]:
        tid = target_id.strip().upper()
        ans = answer.strip().upper()
        target = self.instance.target_by_id(tid)
        if target is None:
            self.submissions.append(
                SubmissionRecord(tid, ans, False, False, timestamp, agent_id)
            )
            return False, f"ERROR: Unknown target '{target_id}'."

        if tid in self.solved_targets:
            self.submissions.append(
                SubmissionRecord(tid, ans, ans == target.answer.upper(), True, timestamp, agent_id)
            )
            return True, f"ALREADY SOLVED: {tid} was already solved."

        is_correct = ans == target.answer.upper()
        self.submissions.append(
            SubmissionRecord(tid, ans, is_correct, False, timestamp, agent_id)
        )
        if is_correct:
            self.solved_targets[tid] = (ans, timestamp, agent_id)
            solved_n = len(self.solved_targets)
            total_n = len(self.instance.targets)
            return True, f"CORRECT: {tid} = {ans} ({solved_n}/{total_n} targets solved)."
        return False, f"INCORRECT: '{ans}' is not the final VALUE for {tid}."

    @property
    def all_solved(self) -> bool:
        return len(self.solved_targets) >= len(self.instance.targets)

    def anytime_return(self, at_time: Optional[float] = None) -> float:
        """Fraction of targets solved with timestamp <= at_time."""
        total = len(self.instance.targets)
        if total == 0:
            return 1.0
        if at_time is None:
            return len(self.solved_targets) / total
        solved_by_t = sum(1 for _, (_, ts, _) in self.solved_targets.items() if ts <= at_time)
        return solved_by_t / total

    def return_curve(self) -> List[Tuple[float, float]]:
        """Return sorted (timestamp, cumulative_anytime_return) step points."""
        times = sorted(ts for _, (_, ts, _) in self.solved_targets.items())
        total = len(self.instance.targets)
        curve: List[Tuple[float, float]] = [(0.0, 0.0)]
        for idx, ts in enumerate(times, start=1):
            curve.append((ts, idx / total))
        return curve

    def completion_time(self) -> Optional[float]:
        """Timestamp when the final target was solved, or None if incomplete."""
        if not self.all_solved:
            return None
        return max(ts for _, (_, ts, _) in self.solved_targets.items())
