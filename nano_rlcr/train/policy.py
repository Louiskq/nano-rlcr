"""Batched HuggingFace LLM policy plugged directly into SwarmSimulator.

Implements the ``BatchPolicy`` protocol so ``SwarmSimulator.run_batch(...)`` can
run ``B * G`` parallel swarm episodes and dispatch all ready agent turns to the
GPU in chunked left-padded ``model.generate(...)`` calls.
"""

from __future__ import annotations

from typing import Any, List, Optional, Sequence

import torch

from nano_rlcr.env.simulator import RolloutRequest, RolloutResponse
from nano_rlcr.train.trajectory import format_chat_fallback


class HFBatchPolicy:
    """Batched autoregressive policy backed by a HuggingFace CausalLM."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        *,
        max_new_tokens: int = 192,
        temperature: float = 0.8,
        top_p: float = 0.95,
        gen_batch_size: int = 32,
        max_prompt_tokens: int = 2560,
        enable_thinking: bool = False,
        device: Optional[torch.device] = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.gen_batch_size = max(1, gen_batch_size)
        self.max_prompt_tokens = max_prompt_tokens
        self.enable_thinking = enable_thinking
        self.device = device or next(model.parameters()).device

        if getattr(self.tokenizer, "pad_token_id", None) is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def _render_prompt(self, req: RolloutRequest) -> str:
        has_template = getattr(self.tokenizer, "chat_template", None) is not None
        if has_template and hasattr(self.tokenizer, "apply_chat_template"):
            try:
                return str(
                    self.tokenizer.apply_chat_template(
                        list(req.messages),
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=self.enable_thinking,
                    )
                )
            except TypeError:
                return str(
                    self.tokenizer.apply_chat_template(
                        list(req.messages),
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                )
        return format_chat_fallback(req.messages, add_generation_prompt=True)

    @torch.no_grad()
    def generate_batch(self, requests: Sequence[RolloutRequest]) -> List[RolloutResponse]:
        if not requests:
            return []

        was_training = self.model.training
        prev_padding_side = getattr(self.tokenizer, "padding_side", "right")
        prev_use_cache = getattr(getattr(self.model, "config", None), "use_cache", True)
        had_grad_ckpt = bool(getattr(self.model, "is_gradient_checkpointing", False))
        merged = False

        self.model.eval()
        self.tokenizer.padding_side = "left"
        if had_grad_ckpt and hasattr(self.model, "gradient_checkpointing_disable"):
            self.model.gradient_checkpointing_disable()
        if hasattr(self.model, "config"):
            self.model.config.use_cache = True
        if hasattr(self.model, "merge_adapter"):
            self.model.merge_adapter()
            merged = True

        responses: List[RolloutResponse] = []
        try:
            prompts = [self._render_prompt(req) for req in requests]
            do_sample = self.temperature > 0.0

            for start in range(0, len(prompts), self.gen_batch_size):
                chunk = prompts[start : start + self.gen_batch_size]
                encoded = self.tokenizer(
                    chunk,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=self.max_prompt_tokens,
                    add_special_tokens=False,
                ).to(self.device)

                prompt_len = encoded["input_ids"].shape[1]
                gen_kwargs: dict[str, Any] = {
                    "max_new_tokens": self.max_new_tokens,
                    "do_sample": do_sample,
                    "use_cache": True,
                    "pad_token_id": self.tokenizer.pad_token_id,
                    "eos_token_id": self.tokenizer.eos_token_id,
                }
                if do_sample:
                    gen_kwargs["temperature"] = self.temperature
                    gen_kwargs["top_p"] = self.top_p

                output_ids = self.model.generate(**encoded, **gen_kwargs)
                new_ids = output_ids[:, prompt_len:]

                for row in new_ids:
                    # Count generated tokens up to first pad/eos (inclusive of eos)
                    ids_list = row.tolist()
                    pad_id = self.tokenizer.pad_token_id
                    eos_id = self.tokenizer.eos_token_id
                    trimmed: List[int] = []
                    for tok in ids_list:
                        if tok == pad_id and pad_id != eos_id:
                            break
                        trimmed.append(tok)
                        if eos_id is not None and tok == eos_id:
                            break
                    text = self.tokenizer.decode(trimmed, skip_special_tokens=True).strip()
                    responses.append(
                        RolloutResponse(text=text, token_count=max(1, len(trimmed)))
                    )
        finally:
            if merged and hasattr(self.model, "unmerge_adapter"):
                self.model.unmerge_adapter()
            self.tokenizer.padding_side = prev_padding_side
            if hasattr(self.model, "config"):
                self.model.config.use_cache = prev_use_cache
            if had_grad_ckpt and hasattr(self.model, "gradient_checkpointing_enable"):
                self.model.gradient_checkpointing_enable()
            if was_training:
                self.model.train()

        return responses
