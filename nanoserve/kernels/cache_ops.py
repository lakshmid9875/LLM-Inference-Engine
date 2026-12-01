"""Scatter freshly computed K/V into the paged cache."""
import torch
import triton
import triton.language as tl


@triton.jit
def _reshape_and_cache_kernel(
    K, V, KCache, VCache, Slots,
    stride_kt, stride_kh, stride_vt, stride_vh,
    stride_cb, stride_cs, stride_ch,
    HEAD_DIM: tl.constexpr, BLOCK_SIZE: tl.constexpr,
):
    t = tl.program_id(0)
    h = tl.program_id(1)
    slot = tl.load(Slots + t)                 # int64: global slot = block * BLOCK_SIZE + offset
    blk = slot // BLOCK_SIZE
    off = slot % BLOCK_SIZE
    d = tl.arange(0, HEAD_DIM)
    k = tl.load(K + t * stride_kt + h * stride_kh + d)
    v = tl.load(V + t * stride_vt + h * stride_vh + d)
    dst = blk * stride_cb + off * stride_cs + h * stride_ch + d
    tl.store(KCache + dst, k)
    tl.store(VCache + dst, v)


def reshape_and_cache(k: torch.Tensor, v: torch.Tensor,
                      k_cache: torch.Tensor, v_cache: torch.Tensor,
                      slot_mapping: torch.Tensor) -> None:
    """k, v: [T, KVH, D]; caches: [num_blocks, block_size, KVH, D]; slot_mapping: [T] int64."""
    T, KVH, D = k.shape
    assert k.stride(-1) == 1 and v.stride(-1) == 1
    assert k_cache.stride() == v_cache.stride()
    assert slot_mapping.dtype == torch.int64 and slot_mapping.numel() == T
    _reshape_and_cache_kernel[(T, KVH)](
        k, v, k_cache, v_cache, slot_mapping,
        k.stride(0), k.stride(1), v.stride(0), v.stride(1),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
        HEAD_DIM=D, BLOCK_SIZE=k_cache.shape[1],
    )
