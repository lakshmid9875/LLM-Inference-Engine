"""Turns scheduler batches into kernel inputs and runs the model."""
from __future__ import annotations

from typing import List, Optional

import numpy as np
import torch

from .kv_cache import KVCache
from .model import AttnMetadata, LlamaForCausalLM
from .sequence import Sequence
from .utils import cdiv


class ModelRunner:
    def __init__(self, model: LlamaForCausalLM, kv_cache: KVCache, block_size: int, device):
        self.model, self.kv, self.bs, self.device = model, kv_cache, block_size, device

    def _slots(self, block_table: List[int], start: int, end: int) -> np.ndarray:
        pos = np.arange(start, end)
        return np.asarray(block_table, dtype=np.int64)[pos // self.bs] * self.bs + pos % self.bs

    def _t(self, arr, dtype) -> torch.Tensor:
        return torch.as_tensor(np.asarray(arr), dtype=dtype, device=self.device)

    @torch.inference_mode()
    def prefill(self, seqs: List[Sequence], compute_logits: bool = True) -> Optional[torch.Tensor]:
        """Process every token of each sequence (no cached prefix). Returns last-token logits [B, V]."""
        ids, pos, slots, cu = [], [], [], [0]
        for s in seqs:
            n = s.num_tokens
            ids.extend(s.token_ids)
            pos.append(np.arange(n))
            slots.append(self._slots(s.block_table, 0, n))
            cu.append(cu[-1] + n)
        meta = AttnMetadata(
            is_prefill=True,
            slot_mapping=self._t(np.concatenate(slots), torch.int64),
            cu_seqlens=self._t(cu, torch.int32),
            max_seqlen=max(b - a for a, b in zip(cu, cu[1:])),
        )
        last = self._t(np.asarray(cu[1:]) - 1, torch.int64)
        return self.model(self._t(ids, torch.int64), self._t(np.concatenate(pos), torch.int64),
                          meta, self.kv, logits_indices=last, compute_logits=compute_logits)

    @torch.inference_mode()
    def paged_forward(self, seqs: List[Sequence], input_ids: torch.Tensor,
                      start_pos: List[int]) -> torch.Tensor:
        """
        Run Q tokens per sequence on top of the cached prefix.
        input_ids: [B, Q] (device tensor), token j of row b sits at position start_pos[b] + j.
        Returns logits [B, Q, V].
        """
        B, Q = input_ids.shape
        pos = np.concatenate([np.arange(s0, s0 + Q) for s0 in start_pos])
        slots = np.concatenate([self._slots(s.block_table, s0, s0 + Q) for s, s0 in zip(seqs, start_pos)])
        ctx = np.asarray([s0 + Q for s0 in start_pos], dtype=np.int32)
        max_blocks = cdiv(int(ctx.max()), self.bs)
        tables = np.zeros((B, max_blocks), dtype=np.int32)
        for i, s in enumerate(seqs):
            n = cdiv(int(ctx[i]), self.bs)
            tables[i, :n] = s.block_table[:n]
        meta = AttnMetadata(
            is_prefill=False,
            slot_mapping=self._t(slots, torch.int64),
            block_tables=self._t(tables, torch.int32),
            context_lens=self._t(ctx, torch.int32),
        )
        logits = self.model(input_ids.reshape(-1), self._t(pos, torch.int64), meta, self.kv)
        return logits.view(B, Q, -1)
