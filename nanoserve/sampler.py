"""Batched, per-sequence sampling: temperature, top-k, top-p, greedy.

`logits_to_probs` returns the *processed* distribution actually sampled from.
Speculative decoding needs it explicitly: the rejection-sampling acceptance test
compares the target's and the draft's processed distributions.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

import torch
import torch.nn.functional as F

from .config import SamplingParams


@dataclass
class SamplingTensors:
    temperature: torch.Tensor   # [N] float32, <= 0 => greedy
    top_k: torch.Tensor         # [N] long (vocab_size when disabled)
    top_p: torch.Tensor         # [N] float32
    all_greedy: bool
    needs_filter: bool          # any row uses top-k / top-p

    @classmethod
    def from_params(cls, params: List[SamplingParams], vocab_size: int, device) -> "SamplingTensors":
        temp = torch.tensor([p.temperature for p in params], dtype=torch.float32, device=device)
        top_k = torch.tensor([p.top_k if 0 < p.top_k < vocab_size else vocab_size for p in params],
                             dtype=torch.long, device=device)
        top_p = torch.tensor([min(max(p.top_p, 1e-6), 1.0) for p in params],
                             dtype=torch.float32, device=device)
        all_greedy = all(p.temperature <= 0 for p in params)
        needs_filter = any(p.temperature > 0 and (0 < p.top_k < vocab_size or p.top_p < 1.0)
                           for p in params)
        return cls(temp, top_k, top_p, all_greedy, needs_filter)

    def expand(self, n: int) -> "SamplingTensors":
        """Repeat each row n times (row-major), for [B, n, V] -> [B*n, V] logits."""
        return SamplingTensors(self.temperature.repeat_interleave(n), self.top_k.repeat_interleave(n),
                               self.top_p.repeat_interleave(n), self.all_greedy, self.needs_filter)


def logits_to_probs(logits: torch.Tensor, st: SamplingTensors) -> torch.Tensor:
    """logits: [N, V] -> processed probabilities [N, V] (float32). Greedy rows are one-hot."""
    logits = logits.float()
    V = logits.shape[-1]
    greedy = st.temperature <= 0
    if st.all_greedy:
        return F.one_hot(logits.argmax(-1), V).float()

    x = logits / torch.where(greedy, torch.ones_like(st.temperature), st.temperature)[:, None]
    if st.needs_filter:
        sorted_x, idx = x.sort(dim=-1, descending=True)
        ranks = torch.arange(V, device=x.device)[None, :]
        sorted_x = sorted_x.masked_fill(ranks >= st.top_k[:, None], float("-inf"))
        sp = sorted_x.softmax(-1)
        mass_before = sp.cumsum(-1) - sp                      # keep a token while the mass before it < top_p
        sp = sp.masked_fill(mass_before >= st.top_p[:, None], 0.0)
        sp = sp / sp.sum(-1, keepdim=True)
        probs = torch.zeros_like(sp).scatter_(-1, idx, sp)
    else:
        probs = x.softmax(-1)

    if bool(greedy.any()):
        probs = torch.where(greedy[:, None], F.one_hot(logits.argmax(-1), V).float(), probs)
    return probs


def sample(logits: torch.Tensor, st: SamplingTensors) -> torch.Tensor:
    """logits: [N, V] -> token ids [N]."""
    if st.all_greedy:
        return logits.argmax(-1)
    return torch.multinomial(logits_to_probs(logits, st), 1).squeeze(-1)
