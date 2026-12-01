"""Fused causal flash-attention for prefill over packed (varlen) sequences."""
import math
from typing import Optional

import torch
import triton
import triton.language as tl


@triton.jit
def _prefill_attention_kernel(
    Out, Q, K, V, CuSeqlens, sm_scale,
    stride_qt, stride_qh, stride_kt, stride_kh, stride_vt, stride_vh, stride_ot, stride_oh,
    H: tl.constexpr, GROUP: tl.constexpr, HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // H
    h = pid_bh % H
    kvh = h // GROUP

    start = tl.load(CuSeqlens + b)
    seqlen = tl.load(CuSeqlens + b + 1) - start

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    dims = tl.arange(0, HEAD_DIM)
    m_valid = offs_m < seqlen

    q_ptrs = Q + (start + offs_m)[:, None] * stride_qt + h * stride_qh + dims[None, :]
    q = tl.load(q_ptrs, mask=m_valid[:, None], other=0.0)

    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    # Causal: this row-block only needs keys up to its last row. Programs that
    # start past the end of a (shorter) sequence get an empty loop and store nothing.
    hi = tl.minimum((pid_m + 1) * BLOCK_M, seqlen)
    hi = tl.where(pid_m * BLOCK_M < seqlen, hi, 0)
    for n0 in range(0, hi, BLOCK_N):
        n = n0 + offs_n
        n_valid = n < seqlen
        k_ptrs = K + (start + n)[None, :] * stride_kt + kvh * stride_kh + dims[:, None]
        k = tl.load(k_ptrs, mask=n_valid[None, :], other=0.0)
        s = tl.dot(q, k) * sm_scale
        s = tl.where((offs_m[:, None] >= n[None, :]) & n_valid[None, :], s, float("-inf"))

        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        p = tl.exp(s - m_new[:, None])
        alpha = tl.exp(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, axis=1)

        v_ptrs = V + (start + n)[:, None] * stride_vt + kvh * stride_vh + dims[None, :]
        v = tl.load(v_ptrs, mask=n_valid[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new

    acc = acc / l_i[:, None]
    o_ptrs = Out + (start + offs_m)[:, None] * stride_ot + h * stride_oh + dims[None, :]
    tl.store(o_ptrs, acc.to(Out.dtype.element_ty), mask=m_valid[:, None])


def prefill_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                      cu_seqlens: torch.Tensor, max_seqlen: int,
                      sm_scale: Optional[float] = None) -> torch.Tensor:
    """
    q: [T, H, D]; k, v: [T, KVH, D]  (all sequences packed along T)
    cu_seqlens: [B + 1] int32 cumulative lengths. Causal within each sequence.
    """
    T, H, D = q.shape
    KVH = k.shape[1]
    B = cu_seqlens.numel() - 1
    assert H % KVH == 0 and D in (16, 32, 64, 128)
    assert q.stride(-1) == 1 and k.stride(-1) == 1 and v.stride(-1) == 1
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(D)
    out = torch.empty_like(q)
    BLOCK_M, BLOCK_N = 64, 64
    grid = (triton.cdiv(max_seqlen, BLOCK_M), B * H)
    _prefill_attention_kernel[grid](
        out, q, k, v, cu_seqlens, sm_scale,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), v.stride(0), v.stride(1),
        out.stride(0), out.stride(1),
        H=H, GROUP=H // KVH, HEAD_DIM=D, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        num_warps=4, num_stages=2,
    )
    return out
