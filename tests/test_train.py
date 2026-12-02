"""Unit & end-to-end CPU tests for Phase 2 RLCR training components."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import List, Sequence

import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn

from nano_rlcr.env import (
    RolloutRequest,
    RolloutResponse,
)
from nano_rlcr.eval import CoordinatedSwarmPolicy, UnorganizedCommPolicy
from nano_rlcr.train.config import RLCRConfig
from nano_rlcr.train.loss import (
    collate_trajectories,
    compute_rlcr_loss,
    sequence_logprobs,
)
from nano_rlcr.train.rlcr import RLCRTrainer
from nano_rlcr.train.trajectory import tokenize_agent_conversation


class _ByteTokenizer:
    """Deterministic ASCII tokenizer (vocab 130) for zero-download unit tests."""

    pad_token_id = 0
    eos_token_id = 1
    chat_template = None

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        return [min(ord(c), 127) + 2 for c in text]

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        chars = []
        for idx in ids:
            if skip_special_tokens and idx in (self.pad_token_id, self.eos_token_id):
                continue
            chars.append(chr(max(0, idx - 2)))
        return "".join(chars)


class _TinyCausalLM(nn.Module):
    """Minimal causal LM with an optional adapter toggle to test ref-KL flow."""

    def __init__(self, vocab_size: int = 132, d_model: int = 24) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model)
        self.base_head = nn.Linear(d_model, vocab_size, bias=False)
        self.adapter = nn.Linear(d_model, vocab_size, bias=False)
        nn.init.zeros_(self.adapter.weight)
        self._adapter_enabled = True

    @contextmanager
    def disable_adapter(self):
        prev = self._adapter_enabled
        self._adapter_enabled = False
        try:
            yield
        finally:
            self._adapter_enabled = prev

    def forward(self, input_ids: torch.Tensor, attention_mask=None, use_cache: bool = False):
        h = self.emb(input_ids)
        logits = self.base_head(h)
        if self._adapter_enabled:
            logits = logits + self.adapter(h)
        return logits


class _MixedQualityPolicy:
    """Alternates Coordinated vs. Unorganized policies across rollouts so std(R) > 0."""

    def __init__(self) -> None:
        self._good = CoordinatedSwarmPolicy()
        self._noisy = UnorganizedCommPolicy(seed=13)

    def generate_batch(self, requests: Sequence[RolloutRequest]) -> List[RolloutResponse]:
        out: List[RolloutResponse] = []
        for req in requests:
            if req.episode_idx % 2 == 0:
                out.append(self._good.generate_batch([req])[0])
            else:
                out.append(self._noisy.generate_batch([req])[0])
        return out


def test_t_max_curriculum_and_no_pressure() -> None:
    cfg = RLCRConfig(t_max_start=60.0, t_max_end=100.0, total_steps=5)
    assert cfg.t_max_at_step(0) == pytest.approx(60.0)
    assert cfg.t_max_at_step(2) == pytest.approx(80.0)
    assert cfg.t_max_at_step(4) == pytest.approx(100.0)

    cfg_np = RLCRConfig(reward_mode="no_pressure", t_max_start=60.0, t_max_end=100.0)
    assert cfg_np.latency_config(step=0).t_max >= 180.0
    assert cfg_np.latency_config(for_eval=True).t_max == pytest.approx(100.0)


def test_assistant_only_loss_masking() -> None:
    tok = _ByteTokenizer()
    messages = [
        {"role": "system", "content": "SYSTEM_PROMPT"},
        {"role": "user", "content": "BRIEF_USER_0"},
        {"role": "assistant", "content": '<tool name="read_shard">S00</tool>'},
        {"role": "user", "content": "SHARD_AND_BOARD_MSG"},
        {"role": "assistant", "content": '<tool name="submit" target="T0">XENON-100</tool>'},
        {"role": "user", "content": "TRAILING_UNANSWERED_OBS"},
    ]
    traj = tokenize_agent_conversation(
        tok, messages, agent_id="agent_0", seed=1, advantage=1.25, reward=0.75
    )
    assert traj is not None
    assert len(traj.input_ids) == len(traj.loss_mask)

    masked_text = tok.decode(
        [tid for tid, m in zip(traj.input_ids, traj.loss_mask) if m == 1]
    )
    unmasked_text = tok.decode(
        [tid for tid, m in zip(traj.input_ids, traj.loss_mask) if m == 0]
    )

    assert '<tool name="read_shard">S00</tool>' in masked_text
    assert '<tool name="submit" target="T0">XENON-100</tool>' in masked_text
    assert "SYSTEM_PROMPT" not in masked_text
    assert "BRIEF_USER_0" not in masked_text
    assert "SHARD_AND_BOARD_MSG" not in masked_text
    assert "TRAILING_UNANSWERED_OBS" not in masked_text
    assert "TRAILING_UNANSWERED_OBS" not in unmasked_text
    assert "SHARD_AND_BOARD_MSG" in unmasked_text


def test_rlcr_loss_mask_isolation_clipping_and_kl() -> None:
    torch.manual_seed(0)
    B, T, V = 2, 10, 16
    input_ids = torch.randint(1, V, (B, T))
    # Only positions 5..8 (labels at shifted indices 4..7) are assistant tokens
    loss_mask = torch.zeros((B, T), dtype=torch.float32)
    loss_mask[:, 5:9] = 1.0
    advantages = torch.tensor([1.0, -1.0])

    logits = torch.randn((B, T, V), requires_grad=True)
    lp = sequence_logprobs(logits, input_ids)
    old_lp = lp.detach().clone()
    ref_lp = lp.detach().clone()

    # Identical policy == old == ref -> ratio=1, kl=0, clip_frac=0
    loss, metrics = compute_rlcr_loss(
        lp, old_lp, loss_mask, advantages, ref_logprobs=ref_lp, clip_eps=0.2, kl_coef=0.05
    )
    assert metrics["kl"] == pytest.approx(0.0, abs=1e-6)
    assert metrics["clip_frac"] == pytest.approx(0.0, abs=1e-6)
    assert metrics["mean_ratio"] == pytest.approx(1.0, abs=1e-5)

    # Verify gradients are strictly zero on masked-out observation positions
    loss.backward()
    assert logits.grad is not None
    # Shifted labels at index j correspond to logits at index j (predicting token j+1).
    # Since loss_mask[:, 5:9] == 1, only logits[:, 4:8, :] may have nonzero grad.
    assert logits.grad[:, :4, :].abs().max().item() == 0.0
    assert logits.grad[:, 8:, :].abs().max().item() == 0.0
    assert logits.grad[:, 4:8, :].abs().max().item() > 0.0

    # Shifted policy triggers clipping and strictly positive Schulman KL
    shifted_lp = (old_lp + 1.5).detach().requires_grad_(True)
    _, shifted_metrics = compute_rlcr_loss(
        shifted_lp,
        old_lp,
        loss_mask,
        advantages,
        ref_logprobs=ref_lp,
        clip_eps=0.2,
        kl_coef=0.05,
    )
    assert shifted_metrics["clip_frac"] == pytest.approx(1.0)
    assert shifted_metrics["kl"] > 0.0


def test_rlcr_trainer_end_to_end_tiny_lm(tmp_path: Path) -> None:
    cfg = RLCRConfig(
        model_name="tiny-test-lm",
        num_agents=2,
        num_targets=4,
        hops=2,
        num_shards=8,
        t_max_start=35.0,
        t_max_end=45.0,
        tasks_per_step=1,
        group_size=4,
        total_steps=2,
        ppo_epochs=2,
        micro_batch_size=4,
        max_seq_len=4096,
        sft_warmup_steps=2,
        sft_episodes=4,
        sft_source="mixed",
        eval_every=1,
        eval_episodes=2,
        village_eval_agents=4,
        save_every=2,
        output_dir=str(tmp_path / "run"),
        seed=7,
    )
    tok = _ByteTokenizer()
    model = _TinyCausalLM()
    before_adapter = model.adapter.weight.detach().clone()

    trainer = RLCRTrainer(
        cfg,
        model=model,
        tokenizer=tok,
        policy=_MixedQualityPolicy(),
        device=torch.device("cpu"),
    )
    history = trainer.train()

    assert len(history) == 2
    assert history[0]["assistant_tokens"] > 0
    assert history[0]["skipped_zero_var"] == 0.0
    assert not torch.allclose(model.adapter.weight.detach(), before_adapter)
    assert (tmp_path / "run" / "config.json").exists()
    assert (tmp_path / "run" / "metrics.jsonl").exists()
    assert (tmp_path / "run" / "training_curves.svg").exists()
    assert (tmp_path / "run" / "plots" / "pareto_step_0000.svg").exists()
    assert (tmp_path / "run" / "plots" / "swimlane_step_0000.svg").exists()
    assert (tmp_path / "run" / "checkpoints" / "step_0001" / "model.pt").exists()
    # Verify Village Problem zero-shot eval metric was recorded
    assert "eval_village_return" in history[0]
    assert "eval_board_off_return" in history[0]
