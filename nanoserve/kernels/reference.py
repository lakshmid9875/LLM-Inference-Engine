"""Slow, obviously-correct PyTorch attention used to test the Triton kernels."""
import math
from typing import Optional

import torch


def paged_attention_ref(q, k_cache, v_cache, block_tables, context_lens,
                        sm_scale: Optional[float] = None):
    B, Q_LEN, H, D = q.shape
    _, BS, KVH, _ = k_cache.shape
    group = H // KVH
    scale = sm_scale if sm_scale is not None else 1.0 / math.sqrt(D)
    out = torch.empty_like(q)
    for b in range(B):
        ctx = int(context_lens[b])
        n_blocks = -(-ctx // BS)
        blocks = block_tables[b, :n_blocks].long()
        k = k_cache[blocks].reshape(-1, KVH, D)[:ctx].repeat_interleave(group, dim=1)  # [ctx, H, D]
        v = v_cache[blocks].reshape(-1, KVH, D)[:ctx].repeat_interleave(group, dim=1)
        scores = torch.einsum("qhd,khd->hqk", q[b].float(), k.float()) * scale
        q_pos = ctx - Q_LEN + torch.arange(Q_LEN, device=q.device)
        mask = torch.arange(ctx, device=q.device)[None, :] <= q_pos[:, None]   # [Q, ctx]
        scores = scores.masked_fill(~mask[None], float("-inf"))
        out[b] = torch.einsum("hqk,khd->qhd", scores.softmax(-1), v.float()).to(q.dtype)
    return out


def prefill_attention_ref(q, k, v, cu_seqlens, sm_scale: Optional[float] = None):
    T, H, D = q.shape
    KVH = k.shape[1]
    group = H // KVH
    scale = sm_scale if sm_scale is not None else 1.0 / math.sqrt(D)
    out = torch.empty_like(q)
    for b in range(cu_seqlens.numel() - 1):
        s, e = int(cu_seqlens[b]), int(cu_seqlens[b + 1])
        n = e - s
        kk = k[s:e].repeat_interleave(group, dim=1)
        vv = v[s:e].repeat_interleave(group, dim=1)
        scores = torch.einsum("qhd,khd->hqk", q[s:e].float(), kk.float()) * scale
        causal = torch.ones(n, n, dtype=torch.bool, device=q.device).tril()
        scores = scores.masked_fill(~causal[None], float("-inf"))
        out[s:e] = torch.einsum("hqk,khd->qhd", scores.softmax(-1), vv.float()).to(q.dtype)
    return out
