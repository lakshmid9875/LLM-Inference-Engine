"""Fused paged attention over the block-table KV cache.

One kernel serves three situations, because all of them are "a few query
tokens attending to a cached prefix + themselves":

  * decode           Q_LEN = 1
  * speculative      Q_LEN = k + 1 (verification of k draft tokens)
  * draft catch-up   Q_LEN = 2

Layout: one program per (sequence, KV head). The GROUP query heads that share a
KV head (grouped-query attention) and the Q_LEN query positions are stacked into
the M dimension of a single tensor-core `tl.dot`, so each K/V block is read from
HBM once for all of them. Softmax is computed online (flash-attention style),
and the causal mask is positional: query i of a sequence with context length
`ctx` sits at absolute position ctx - Q_LEN + i.
"""
import math
from typing import Optional

import torch
import triton
import triton.language as tl


@triton.jit
def _paged_attention_kernel(
    Out, Q, KCache, VCache, BlockTables, ContextLens, sm_scale,
    stride_qb, stride_qq, stride_qh,
    stride_ob, stride_oq, stride_oh,
    stride_cb, stride_cs, stride_ch,
    stride_bt,
    Q_LEN: tl.constexpr, GROUP: tl.constexpr, BLOCK_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr, BLOCK_M: tl.constexpr,
):
    b = tl.program_id(0)
    kvh = tl.program_id(1)
    ctx = tl.load(ContextLens + b)

    rows = tl.arange(0, BLOCK_M)             # row r  ->  (query position r // GROUP, head r % GROUP)
    q_idx = rows // GROUP
    head = kvh * GROUP + rows % GROUP
    row_mask = rows < Q_LEN * GROUP
    dims = tl.arange(0, HEAD_DIM)

    q_ptrs = Q + b * stride_qb + q_idx[:, None] * stride_qq + head[:, None] * stride_qh + dims[None, :]
    q = tl.load(q_ptrs, mask=row_mask[:, None], other=0.0)
    q_pos = ctx - Q_LEN + q_idx              # absolute position of every query row

    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    slots = tl.arange(0, BLOCK_SIZE)
    num_blocks = tl.cdiv(ctx, BLOCK_SIZE)
    for blk in range(0, num_blocks):
        phys = tl.load(BlockTables + b * stride_bt + blk).to(tl.int64)
        k_pos = blk * BLOCK_SIZE + slots
        in_ctx = k_pos < ctx

        base = phys * stride_cb + slots * stride_cs      # [BLOCK_SIZE]
        k_ptrs = KCache + base[None, :] + kvh * stride_ch + dims[:, None]   # [D, BLOCK_SIZE]
        k = tl.load(k_ptrs, mask=in_ctx[None, :], other=0.0)
        s = tl.dot(q, k) * sm_scale                                         # [M, BLOCK_SIZE]
        s = tl.where((k_pos[None, :] <= q_pos[:, None]) & in_ctx[None, :], s, float("-inf"))

        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        p = tl.exp(s - m_new[:, None])
        alpha = tl.exp(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, axis=1)

        v_ptrs = VCache + base[:, None] + kvh * stride_ch + dims[None, :]   # [BLOCK_SIZE, D]
        v = tl.load(v_ptrs, mask=in_ctx[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new

    acc = acc / l_i[:, None]
    o_ptrs = Out + b * stride_ob + q_idx[:, None] * stride_oq + head[:, None] * stride_oh + dims[None, :]
    tl.store(o_ptrs, acc.to(Out.dtype.element_ty), mask=row_mask[:, None])


def paged_attention(q: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor,
                    block_tables: torch.Tensor, context_lens: torch.Tensor,
                    sm_scale: Optional[float] = None) -> torch.Tensor:
    """
    q:            [B, Q_LEN, H, D]   queries (their K/V must already be in the cache)
    k_cache:      [num_blocks, block_size, KVH, D]
    block_tables: [B, max_blocks] int32
    context_lens: [B] int32          total tokens per sequence, *including* the Q_LEN new ones
    returns       [B, Q_LEN, H, D]
    """
    B, Q_LEN, H, D = q.shape
    _, BS, KVH, _ = k_cache.shape
    assert H % KVH == 0 and D in (16, 32, 64, 128, 256)
    assert BS >= 16 and (BS & (BS - 1)) == 0, "block_size must be a power of two >= 16"
    assert q.stride(-1) == 1 and k_cache.stride() == v_cache.stride()
    group = H // KVH
    block_m = max(16, triton.next_power_of_2(Q_LEN * group))
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(D)
    out = torch.empty_like(q)
    _paged_attention_kernel[(B, KVH)](
        out, q, k_cache, v_cache, block_tables, context_lens, sm_scale,
        q.stride(0), q.stride(1), q.stride(2),
        out.stride(0), out.stride(1), out.stride(2),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
        block_tables.stride(0),
        Q_LEN=Q_LEN, GROUP=group, BLOCK_SIZE=BS, HEAD_DIM=D, BLOCK_M=block_m,
        num_warps=4, num_stages=2,
    )
    return out
