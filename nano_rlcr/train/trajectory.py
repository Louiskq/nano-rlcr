"""Multi-turn conversation tokenization with exact assistant-only loss masking.

Why this module matters:
------------------------
In multi-turn agent RL, each agent's transcript alternates between:
  [system, user_0, assistant_0, user_1, assistant_1, ..., user_K, assistant_K]

We MUST compute the RLCR policy gradient ONLY on ``assistant_k`` tokens
(``loss_mask = 1``) and NEVER on system prompts, shard contents, tool outputs,
or incoming teammate board messages (``loss_mask = 0``).

Rather than fragile regex parsing of model-specific special tokens, we compute
exact assistant spans using incremental prefix tokenization:
  - ``prefix_before = tokenize(messages[:i], add_generation_prompt=True)``
  - ``prefix_after  = tokenize(messages[:i+1], add_generation_prompt=False)``
Every token in ``[len(prefix_before) : len(prefix_after)]`` belongs to that
assistant turn (including its end-of-turn stop token).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

from nano_rlcr.env.simulator import SwarmRollout


@dataclass
class TokenizedTrajectory:
    """Single agent's full multi-turn trajectory ready for RLCR / SFT updates."""

    agent_id: str
    seed: int
    input_ids: List[int]
    loss_mask: List[int]  # 1 on assistant-generated tokens, 0 elsewhere
    advantage: float
    reward: float

    @property
    def num_assistant_tokens(self) -> int:
        return sum(self.loss_mask)


def format_chat_fallback(
    messages: Sequence[Dict[str, str]], add_generation_prompt: bool = False
) -> str:
    """Deterministic fallback formatter for tokenizers without a chat_template."""
    chunks: List[str] = []
    for m in messages:
        chunks.append(f"<|{m['role']}|>\n{m['content']}\n")
    if add_generation_prompt:
        chunks.append("<|assistant|>\n")
    return "".join(chunks)


def render_chat(
    tokenizer: Any,
    messages: Sequence[Dict[str, str]],
    add_generation_prompt: bool = False,
    enable_thinking: bool = False,
) -> str:
    """Render a message list to text using chat_template when available."""
    has_template = getattr(tokenizer, "chat_template", None) is not None
    if has_template and hasattr(tokenizer, "apply_chat_template"):
        try:
            return str(
                tokenizer.apply_chat_template(
                    list(messages),
                    tokenize=False,
                    add_generation_prompt=add_generation_prompt,
                    enable_thinking=enable_thinking,
                )
            )
        except TypeError:
            return str(
                tokenizer.apply_chat_template(
                    list(messages),
                    tokenize=False,
                    add_generation_prompt=add_generation_prompt,
                )
            )
    return format_chat_fallback(messages, add_generation_prompt=add_generation_prompt)


def encode_chat(
    tokenizer: Any,
    messages: Sequence[Dict[str, str]],
    add_generation_prompt: bool = False,
    enable_thinking: bool = False,
) -> List[int]:
    """Encode a message list to token IDs using chat_template when available."""
    rendered = render_chat(
        tokenizer,
        messages,
        add_generation_prompt=add_generation_prompt,
        enable_thinking=enable_thinking,
    )
    if hasattr(tokenizer, "encode"):
        return list(tokenizer.encode(rendered, add_special_tokens=False))
    raise TypeError("Tokenizer must implement encode(...) or apply_chat_template(...)")


def _tokenize_with_offsets(
    tokenizer: Any,
    full_text: str,
    trimmed: Sequence[Dict[str, str]],
) -> Optional[tuple[List[int], List[int]]]:
    """Exact character-offset assistant masking (immune to Qwen3 <think> template quirks)."""
    if not getattr(tokenizer, "is_fast", False):
        return None
    try:
        enc = tokenizer(
            full_text,
            add_special_tokens=False,
            return_offsets_mapping=True,
        )
    except Exception:
        return None

    full_ids = list(enc["input_ids"])
    offsets = enc.get("offset_mapping")
    if offsets is None or len(offsets) != len(full_ids):
        return None

    eos_str = getattr(tokenizer, "eos_token", None) or ""
    eos_id = getattr(tokenizer, "eos_token_id", None)

    spans: List[tuple[int, int]] = []
    cursor = 0
    for msg in trimmed:
        content = msg["content"]
        pos = full_text.find(content, cursor) if content else cursor
        if pos == -1:
            return None
        end = pos + len(content)
        if msg["role"] == "assistant":
            stop_end = end
            if eos_str and full_text.startswith(eos_str, end):
                stop_end = end + len(eos_str)
            spans.append((pos, stop_end))
            cursor = stop_end
        else:
            cursor = end

    loss_mask = [0] * len(full_ids)
    for tok_idx, (s_char, e_char) in enumerate(offsets):
        if s_char == e_char:
            continue
        for sp_start, sp_end in spans:
            if s_char >= sp_start and e_char <= sp_end:
                loss_mask[tok_idx] = 1
                break

    # Guarantee the immediate EOS token right after each assistant span is also
    # masked even when fast tokenizers assign it a zero-width offset.
    if eos_id is not None:
        for tok_idx in range(1, len(full_ids)):
            if full_ids[tok_idx] == eos_id and loss_mask[tok_idx - 1] == 1:
                loss_mask[tok_idx] = 1

    return full_ids, loss_mask


def tokenize_agent_conversation(
    tokenizer: Any,
    messages: Sequence[Dict[str, str]],
    *,
    agent_id: str,
    seed: int,
    advantage: float = 0.0,
    reward: float = 0.0,
    max_seq_len: Optional[int] = None,
    enable_thinking: bool = False,
) -> Optional[TokenizedTrajectory]:
    """Tokenize a multi-turn conversation and mark ONLY assistant tokens with 1."""
    if not messages:
        return None

    # Drop any trailing user observation that had no assistant reply (e.g. cut off at T_max)
    trimmed = list(messages)
    while trimmed and trimmed[-1]["role"] != "assistant":
        trimmed.pop()
    if not trimmed:
        return None

    full_text = render_chat(
        tokenizer, trimmed, add_generation_prompt=False, enable_thinking=enable_thinking
    )
    offset_result = _tokenize_with_offsets(tokenizer, full_text, trimmed)
    if offset_result is not None:
        full_ids, loss_mask = offset_result
    else:
        full_ids = encode_chat(
            tokenizer, trimmed, add_generation_prompt=False, enable_thinking=enable_thinking
        )
        loss_mask = [0] * len(full_ids)
        for idx, msg in enumerate(trimmed):
            if msg["role"] != "assistant":
                continue
            prefix_before = encode_chat(
                tokenizer,
                trimmed[:idx],
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
            prefix_after = encode_chat(
                tokenizer,
                trimmed[: idx + 1],
                add_generation_prompt=False,
                enable_thinking=enable_thinking,
            )
            start = len(prefix_before)
            end = min(len(prefix_after), len(full_ids))
            for pos in range(start, end):
                loss_mask[pos] = 1

    if max_seq_len is not None and len(full_ids) > max_seq_len:
        full_ids = full_ids[:max_seq_len]
        loss_mask = loss_mask[:max_seq_len]

    if sum(loss_mask) == 0:
        return None

    return TokenizedTrajectory(
        agent_id=agent_id,
        seed=seed,
        input_ids=full_ids,
        loss_mask=loss_mask,
        advantage=advantage,
        reward=reward,
    )


def extract_rollout_trajectories(
    rollouts: Sequence[SwarmRollout],
    tokenizer: Any,
    *,
    max_seq_len: Optional[int] = None,
    skip_zero_advantage: bool = False,
    enable_thinking: bool = False,
    eps: float = 1e-8,
) -> List[TokenizedTrajectory]:
    """Flatten a batch of SwarmRollouts into per-agent TokenizedTrajectories.

    Every agent inside rollout ``i`` inherits the exact same flat collective
    advantage ``rollout.advantage`` (RLCR).
    """
    trajs: List[TokenizedTrajectory] = []
    for r in rollouts:
        if skip_zero_advantage and abs(r.advantage) < eps:
            continue
        for agent in r.agents:
            if not agent.turns:
                continue
            traj = tokenize_agent_conversation(
                tokenizer,
                agent.messages,
                agent_id=agent.agent_id,
                seed=r.instance.seed,
                advantage=r.advantage,
                reward=r.reward,
                max_seq_len=max_seq_len,
                enable_thinking=enable_thinking,
            )
            if traj is not None:
                trajs.append(traj)
    return trajs
