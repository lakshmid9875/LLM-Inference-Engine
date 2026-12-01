"""LLMEngine: the top-level loop (schedule -> run -> sample -> bookkeeping)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence as Seq, Union

import torch
from transformers import AutoTokenizer

from .block_allocator import BlockAllocator
from .config import EngineConfig, SamplingParams
from .kv_cache import KVCache
from .loader import load_model, resolve_model_path
from .model_runner import ModelRunner
from .sampler import SamplingTensors, logits_to_probs, sample
from .scheduler import Scheduler
from .sequence import Sequence
from .speculative import rejection_sample
from .utils import cdiv


@dataclass
class RequestOutput:
    seq_id: int
    prompt_token_ids: List[int]
    token_ids: List[int]
    text: str
    finish_reason: Optional[str]


@dataclass
class EngineStats:
    steps: int = 0
    prefill_tokens: int = 0
    generated_tokens: int = 0
    spec_proposed: int = 0
    spec_accepted: int = 0

    @property
    def acceptance_rate(self) -> float:
        return self.spec_accepted / self.spec_proposed if self.spec_proposed else 0.0


class LLMEngine:
    def __init__(self, model: str, draft_model: Optional[str] = None,
                 config: Optional[EngineConfig] = None):
        self.cfg = cfg = config or EngineConfig()
        torch.manual_seed(cfg.seed)
        dtype = getattr(torch, cfg.dtype)
        self.device = torch.device(cfg.device)
        self.k = cfg.num_speculative_tokens if draft_model else 0
        self.stats = EngineStats()

        path = resolve_model_path(model)
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        rope_len = cfg.max_model_len + self.k + 2
        target, self.model_cfg = load_model(path, dtype, self.device, rope_len)
        cfg.max_model_len = min(cfg.max_model_len, self.model_cfg.max_position_embeddings)

        draft, draft_cfg = None, None
        if draft_model:
            draft, draft_cfg = load_model(resolve_model_path(draft_model), dtype, self.device, rope_len)
            if draft_cfg.vocab_size != self.model_cfg.vocab_size:
                raise ValueError("draft and target models must share a vocabulary")

        # One block allocator, two cache tensors sets: draft and target use the same
        # block tables, so a block id addresses the same token slots in both caches.
        mc = self.model_cfg
        per_block = KVCache.bytes_per_block(mc.num_layers, cfg.block_size, mc.num_kv_heads, mc.head_dim, dtype)
        if draft_cfg:
            per_block += KVCache.bytes_per_block(draft_cfg.num_layers, cfg.block_size,
                                                 draft_cfg.num_kv_heads, draft_cfg.head_dim, dtype)
        num_blocks = cfg.num_gpu_blocks or self._profile_num_blocks(per_block)
        if num_blocks < 2:
            raise RuntimeError("not enough GPU memory left for a KV cache")
        self.num_blocks = num_blocks

        self.runner = ModelRunner(
            target, KVCache(mc.num_layers, num_blocks, cfg.block_size, mc.num_kv_heads, mc.head_dim,
                            dtype, self.device), cfg.block_size, self.device)
        self.draft_runner = None
        if draft:
            self.draft_runner = ModelRunner(
                draft, KVCache(draft_cfg.num_layers, num_blocks, cfg.block_size, draft_cfg.num_kv_heads,
                               draft_cfg.head_dim, dtype, self.device), cfg.block_size, self.device)

        self.allocator = BlockAllocator(num_blocks)
        self.scheduler = Scheduler(self.allocator, cfg.block_size, cfg.max_num_seqs,
                                   cfg.max_num_batched_tokens, lookahead=self.k)

    # ------------------------------------------------------------------ setup
    def _profile_num_blocks(self, bytes_per_block: int) -> int:
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        free, total = torch.cuda.mem_get_info()
        budget = int(total * self.cfg.gpu_memory_utilization) - (total - free)
        return max(0, budget // bytes_per_block)

    # ---------------------------------------------------------------- requests
    def add_request(self, prompt: Union[str, Seq[int]], params: Optional[SamplingParams] = None) -> int:
        params = params or SamplingParams()
        ids = self.tokenizer.encode(prompt) if isinstance(prompt, str) else list(prompt)
        if not ids:
            raise ValueError("empty prompt")
        total = len(ids) + params.max_tokens + (self.k + 1 if self.k else 0)
        if total > self.cfg.max_model_len:
            raise ValueError(f"prompt + max_tokens ({total}) exceeds max_model_len ({self.cfg.max_model_len})")
        if cdiv(total, self.cfg.block_size) > self.num_blocks - self.scheduler.watermark_blocks:
            raise ValueError("request can never fit in the KV cache")
        seq = Sequence(ids, params, self.model_cfg.eos_token_ids)
        self.scheduler.add(seq)
        return seq.seq_id

    def has_unfinished(self) -> bool:
        return self.scheduler.has_unfinished()

    def generate(self, prompts: Seq[Union[str, Seq[int]]],
                 params: Union[None, SamplingParams, Seq[SamplingParams]] = None) -> List[RequestOutput]:
        plist = params if isinstance(params, (list, tuple)) else [params] * len(prompts)
        ids = [self.add_request(p, sp) for p, sp in zip(prompts, plist)]
        done = {}
        while self.has_unfinished():
            for out in self.step():
                done[out.seq_id] = out
        return [done[i] for i in ids]

    # -------------------------------------------------------------------- step
    @torch.inference_mode()
    def step(self) -> List[RequestOutput]:
        batch = self.scheduler.schedule()
        if batch is None:
            return []
        self.stats.steps += 1
        if batch.is_prefill:
            self._prefill(batch.seqs)
        elif self.draft_runner is not None:
            self._speculative_decode(batch.seqs)
        else:
            self._decode(batch.seqs)
        return [self._to_output(s) for s in self.scheduler.collect_finished()]

    def _sampling(self, seqs: List[Sequence]) -> SamplingTensors:
        return SamplingTensors.from_params([s.params for s in seqs], self.model_cfg.vocab_size, self.device)

    def _prefill(self, seqs: List[Sequence]) -> None:
        logits = self.runner.prefill(seqs)                       # [B, V], last token of each prompt
        if self.draft_runner is not None:
            self.draft_runner.prefill(seqs, compute_logits=False)  # only needs its KV filled
        tokens = sample(logits, self._sampling(seqs)).tolist()
        for s, t in zip(seqs, tokens):
            s.append_token(t)
        self.stats.prefill_tokens += sum(s.num_tokens - 1 for s in seqs)
        self.stats.generated_tokens += len(seqs)

    def _decode(self, seqs: List[Sequence]) -> None:
        ids = torch.tensor([[s.last_token_id] for s in seqs], dtype=torch.int64, device=self.device)
        logits = self.runner.paged_forward(seqs, ids, [s.num_tokens - 1 for s in seqs])[:, 0]
        tokens = sample(logits, self._sampling(seqs)).tolist()
        for s, t in zip(seqs, tokens):
            s.append_token(t)
        self.stats.generated_tokens += len(seqs)

    def _speculative_decode(self, seqs: List[Sequence]) -> None:
        """
        Invariant at round start: with T = num_tokens, the target cache holds positions
        [0, T-1) and the draft cache holds [0, T-1) or [0, T-2) (the latter when every
        draft token was accepted last round, since d_k was never fed to the draft).
        The draft therefore always re-processes the last *two* tokens first; the extra
        position is a harmless recompute for sequences that were not lagging.
        """
        k, B, dev = self.k, len(seqs), self.device
        V = self.model_cfg.vocab_size
        st = self._sampling(seqs)
        T = [s.num_tokens for s in seqs]

        # ---- 1. draft proposes k tokens ----
        ids = torch.tensor([s.token_ids[-2:] for s in seqs], dtype=torch.int64, device=dev)
        logits = self.draft_runner.paged_forward(seqs, ids, [t - 2 for t in T])[:, -1]
        draft_tokens, draft_probs = [], []
        for j in range(k):
            q = logits_to_probs(logits, st)
            d = torch.multinomial(q, 1).squeeze(-1)
            draft_tokens.append(d)
            draft_probs.append(q)
            if j < k - 1:
                logits = self.draft_runner.paged_forward(seqs, d.view(B, 1), [t + j for t in T])[:, 0]
        d_tok = torch.stack(draft_tokens, dim=1)        # [B, k]
        q_probs = torch.stack(draft_probs, dim=1)       # [B, k, V]

        # ---- 2. target scores last_token + k drafts in ONE forward pass ----
        last = torch.tensor([[s.last_token_id] for s in seqs], dtype=torch.int64, device=dev)
        t_logits = self.runner.paged_forward(seqs, torch.cat([last, d_tok], dim=1), [t - 1 for t in T])
        p_probs = logits_to_probs(t_logits.reshape(-1, V), st.expand(k + 1)).view(B, k + 1, V)

        # ---- 3. exact rejection sampling ----
        n_acc, final = rejection_sample(p_probs, q_probs, d_tok)
        n_acc, final, d_list = n_acc.tolist(), final.tolist(), d_tok.tolist()
        for s, n, f, d in zip(seqs, n_acc, final, d_list):
            kept = s.append_tokens(d[:n] + [f])
            self.stats.generated_tokens += kept
        self.stats.spec_proposed += k * B
        self.stats.spec_accepted += sum(n_acc)
        # Rejected positions simply sit beyond the new length: they are overwritten
        # by later writes and masked out by context_lens, so no cache rollback is needed.

    def _to_output(self, seq: Sequence) -> RequestOutput:
        return RequestOutput(
            seq_id=seq.seq_id,
            prompt_token_ids=seq.prompt_token_ids,
            token_ids=seq.output_token_ids,
            text=self.tokenizer.decode(seq.output_token_ids, skip_special_tokens=True),
            finish_reason=seq.finish_reason,
        )
