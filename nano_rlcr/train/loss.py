"""Pure-PyTorch RLCR (GRPO / flat collective advantage) loss and masking math.

Kept separate from HuggingFace model loading so the exact loss equations can be
read in ~80 lines and unit-tested cleanly on CPU.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from nano_rlcr.train.trajectory import TokenizedTrajectory


def collate_trajectories(
    trajectories: Sequence[TokenizedTrajectory],
    pad_token_id: int,
    device: Optional[torch.device] = None,
) -> Dict[str, torch.Tensor]:
    """Right-pad a micro-batch of trajectories for causal LM forward passes."""
    if not trajectories:
        raise ValueError("trajectories must be non-empty")

    max_len = max(len(t.input_ids) for t in trajectories)
    bsz = len(trajectories)

    input_ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    loss_mask = torch.zeros((bsz, max_len), dtype=torch.float32)
    advantages = torch.zeros((bsz,), dtype=torch.float32)

    for i, traj in enumerate(trajectories):
        seq_len = len(traj.input_ids)
        input_ids[i, :seq_len] = torch.tensor(traj.input_ids, dtype=torch.long)
        attention_mask[i, :seq_len] = 1
        loss_mask[i, :seq_len] = torch.tensor(traj.loss_mask, dtype=torch.float32)
        advantages[i] = float(traj.advantage)

    batch = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "loss_mask": loss_mask,
        "advantages": advantages,
    }
    if device is not None:
        batch = {k: v.to(device) for k, v in batch.items()}
    return batch


def sequence_logprobs(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
) -> torch.Tensor:
    """Compute per-token log-probabilities ``log p(y_t | y_<t)``.

    Args:
        logits: ``[B, T, V]`` raw next-token logits from a causal LM.
        input_ids: ``[B, T]`` token IDs.

    Returns:
        ``[B, T-1]`` log-probabilities aligned with ``input_ids[:, 1:]`` and
        ``loss_mask[:, 1:]``.
    """
    shift_logits = logits[:, :-1, :].float()
    shift_labels = input_ids[:, 1:]
    log_probs = F.log_softmax(shift_logits, dim=-1)
    token_logprobs = torch.gather(
        log_probs, dim=-1, index=shift_labels.unsqueeze(-1)
    ).squeeze(-1)
    return token_logprobs


def compute_rlcr_loss(
    policy_logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    loss_mask: torch.Tensor,
    advantages: torch.Tensor,
    *,
    ref_logprobs: Optional[torch.Tensor] = None,
    clip_eps: float = 0.2,
    kl_coef: float = 0.02,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute clipped RLCR surrogate + optional unbiased KL penalty.

    Args:
        policy_logprobs: ``[B, T-1]`` current policy log-probs.
        old_logprobs: ``[B, T-1]`` rollout-time policy log-probs (detached).
        loss_mask: ``[B, T]`` or ``[B, T-1]`` binary mask (1 on assistant tokens).
        advantages: ``[B]`` flat collective advantage per trajectory.
        ref_logprobs: Optional ``[B, T-1]`` frozen reference policy log-probs.
        clip_eps: PPO/GRPO clipping epsilon.
        kl_coef: Weight on unbiased Schulman KL penalty ``exp(r) - r - 1``.
    """
    if loss_mask.shape[1] == policy_logprobs.shape[1] + 1:
        mask = loss_mask[:, 1:].float()
    else:
        mask = loss_mask.float()

    denom = mask.sum().clamp_min(1.0)
    adv = advantages.float().unsqueeze(1)  # [B, 1] broadcast to every assistant token

    log_ratio = (policy_logprobs - old_logprobs.detach()).clamp(-20.0, 20.0)
    ratio = torch.exp(log_ratio)
    clipped_ratio = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)

    surr1 = ratio * adv
    surr2 = clipped_ratio * adv
    pg_loss = -(torch.minimum(surr1, surr2) * mask).sum() / denom

    if ref_logprobs is not None and kl_coef > 0.0:
        # Non-negative unbiased KL estimator (Schulman k3):
        # KL(pi || pi_ref) approx = exp(log pi_ref - log pi) - (log pi_ref - log pi) - 1
        delta = (ref_logprobs.detach() - policy_logprobs).clamp(-10.0, 10.0)
        kl_per_token = torch.exp(delta) - delta - 1.0
        kl_mean = (kl_per_token * mask).sum() / denom
    else:
        kl_mean = torch.zeros((), device=policy_logprobs.device, dtype=policy_logprobs.dtype)

    total_loss = pg_loss + kl_coef * kl_mean

    with torch.no_grad():
        clipped = ((ratio - clipped_ratio).abs() > 1e-6).float()
        clip_frac = ((clipped * mask).sum() / denom).item()
        mean_ratio = ((ratio * mask).sum() / denom).item()

    metrics = {
        "loss": float(total_loss.detach().item()),
        "pg_loss": float(pg_loss.detach().item()),
        "kl": float(kl_mean.detach().item()),
        "clip_frac": float(clip_frac),
        "mean_ratio": float(mean_ratio),
        "assistant_tokens": float(mask.sum().item()),
    }
    return total_loss, metrics


def compute_sft_loss(
    policy_logprobs: torch.Tensor,
    loss_mask: torch.Tensor,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Standard masked negative log-likelihood on assistant tokens for cold-start SFT."""
    if loss_mask.shape[1] == policy_logprobs.shape[1] + 1:
        mask = loss_mask[:, 1:].float()
    else:
        mask = loss_mask.float()

    denom = mask.sum().clamp_min(1.0)
    nll = -(policy_logprobs * mask).sum() / denom
    return nll, {
        "sft_loss": float(nll.detach().item()),
        "assistant_tokens": float(mask.sum().item()),
    }
