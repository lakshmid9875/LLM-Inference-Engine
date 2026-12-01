"""Llama-family transformer wired to the paged KV cache and Triton kernels."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig
from .kernels import paged_attention, prefill_attention, reshape_and_cache
from .kv_cache import KVCache


@dataclass
class AttnMetadata:
    is_prefill: bool
    slot_mapping: torch.Tensor                      # [T] int64, cache slot of every input token
    cu_seqlens: Optional[torch.Tensor] = None       # prefill: [B+1] int32
    max_seqlen: int = 0                             # prefill
    block_tables: Optional[torch.Tensor] = None     # paged: [B, max_blocks] int32
    context_lens: Optional[torch.Tensor] = None     # paged: [B] int32 (includes the new tokens)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x.to(dtype)


class RotaryEmbedding:
    """Half-split (HF-style) rotary embedding with optional Llama-3.1 frequency scaling."""

    def __init__(self, cfg: ModelConfig, max_len: int, device):
        D = cfg.head_dim
        inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, D, 2, dtype=torch.float32, device=device) / D))
        rs = cfg.rope_scaling
        if rs and rs.get("rope_type", rs.get("type")) == "llama3":
            inv_freq = self._llama3_scale(inv_freq, rs)
        freqs = torch.outer(torch.arange(max_len, dtype=torch.float32, device=device), inv_freq)
        self.cos, self.sin = freqs.cos(), freqs.sin()      # [max_len, D/2] fp32

    @staticmethod
    def _llama3_scale(inv_freq: torch.Tensor, rs: dict) -> torch.Tensor:
        factor, low, high = rs["factor"], rs["low_freq_factor"], rs["high_freq_factor"]
        old_len = rs["original_max_position_embeddings"]
        wavelen = 2 * math.pi / inv_freq
        scaled = torch.where(wavelen > old_len / low, inv_freq / factor, inv_freq)
        smooth = (old_len / wavelen - low) / (high - low)
        smoothed = (1 - smooth) * inv_freq / factor + smooth * inv_freq
        medium = (wavelen <= old_len / low) & (wavelen >= old_len / high)
        return torch.where(medium, smoothed, scaled)

    def apply(self, q: torch.Tensor, k: torch.Tensor, positions: torch.Tensor):
        cos = self.cos[positions][:, None, :]
        sin = self.sin[positions][:, None, :]

        def rot(x):
            x1, x2 = x.float().chunk(2, dim=-1)
            return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).to(x.dtype)

        return rot(q), rot(k)


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.H, self.KVH, self.D = cfg.num_heads, cfg.num_kv_heads, cfg.head_dim
        self.q_size, self.kv_size = self.H * self.D, self.KVH * self.D
        self.qkv_proj = nn.Linear(cfg.hidden_size, self.q_size + 2 * self.kv_size, bias=False)
        self.o_proj = nn.Linear(self.q_size, cfg.hidden_size, bias=False)
        self.scale = 1.0 / math.sqrt(self.D)

    def forward(self, x, positions, rope, meta: AttnMetadata, k_cache, v_cache):
        q, k, v = self.qkv_proj(x).split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q = q.reshape(-1, self.H, self.D)
        k = k.reshape(-1, self.KVH, self.D)
        v = v.reshape(-1, self.KVH, self.D)
        q, k = rope.apply(q, k, positions)

        reshape_and_cache(k, v, k_cache, v_cache, meta.slot_mapping)
        if meta.is_prefill:
            o = prefill_attention(q, k, v, meta.cu_seqlens, meta.max_seqlen, self.scale)
        else:
            B = meta.context_lens.shape[0]
            o = paged_attention(q.view(B, -1, self.H, self.D), k_cache, v_cache,
                                meta.block_tables, meta.context_lens, self.scale)
        return self.o_proj(o.reshape(-1, self.q_size))


class MLP(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.gate_up_proj = nn.Linear(cfg.hidden_size, 2 * cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x):
        gate, up = self.gate_up_proj(x).chunk(2, dim=-1)
        return self.down_proj(F.silu(gate) * up)


class DecoderLayer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.self_attn = Attention(cfg)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = MLP(cfg)

    def forward(self, x, positions, rope, meta, k_cache, v_cache):
        x = x + self.self_attn(self.input_layernorm(x), positions, rope, meta, k_cache, v_cache)
        return x + self.mlp(self.post_attention_layernorm(x))


class LlamaForCausalLM(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList(DecoderLayer(cfg) for _ in range(cfg.num_layers))
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.lm_head = None if cfg.tie_word_embeddings else nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        self.rope: Optional[RotaryEmbedding] = None   # built by the loader (needs real device memory)

    @torch.inference_mode()
    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor, meta: AttnMetadata,
                kv_cache: KVCache, logits_indices: Optional[torch.Tensor] = None,
                compute_logits: bool = True) -> Optional[torch.Tensor]:
        h = self.embed_tokens(input_ids)
        for i, layer in enumerate(self.layers):
            h = layer(h, positions, self.rope, meta, kv_cache.k[i], kv_cache.v[i])
        if not compute_logits:
            return None
        h = self.norm(h)
        if logits_indices is not None:
            h = h[logits_indices]
        weight = self.embed_tokens.weight if self.lm_head is None else self.lm_head.weight
        return F.linear(h, weight)
