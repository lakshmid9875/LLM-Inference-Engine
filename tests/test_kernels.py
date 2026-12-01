"""Triton kernels vs. the PyTorch reference. Needs a CUDA GPU."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
if not torch.cuda.is_available():
    pytest.skip("CUDA required", allow_module_level=True)

from nanoserve.kernels import paged_attention, prefill_attention, reshape_and_cache  # noqa: E402
from nanoserve.kernels.reference import paged_attention_ref, prefill_attention_ref  # noqa: E402

DEV, DT = "cuda", torch.float16
TOL = dict(atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("H,KVH,D", [(32, 8, 128), (8, 8, 64), (16, 4, 64)])
@pytest.mark.parametrize("q_len", [1, 2, 5])
@pytest.mark.parametrize("block_size", [16, 32])
def test_paged_attention_matches_reference(H, KVH, D, q_len, block_size):
    torch.manual_seed(0)
    B, num_blocks = 5, 256
    k_cache = torch.randn(num_blocks, block_size, KVH, D, device=DEV, dtype=DT)
    v_cache = torch.randn_like(k_cache)
    ctx = torch.randint(q_len, 300, (B,), device=DEV, dtype=torch.int32)
    max_blocks = -(-int(ctx.max()) // block_size)
    perm = torch.randperm(num_blocks, device=DEV)[: B * max_blocks].view(B, max_blocks)  # scattered blocks
    tables = perm.to(torch.int32)
    q = torch.randn(B, q_len, H, D, device=DEV, dtype=DT)
    out = paged_attention(q, k_cache, v_cache, tables, ctx)
    ref = paged_attention_ref(q, k_cache, v_cache, tables, ctx)
    torch.testing.assert_close(out, ref, **TOL)


@pytest.mark.parametrize("H,KVH,D", [(32, 8, 128), (8, 8, 64)])
def test_prefill_attention_matches_reference_varlen(H, KVH, D):
    torch.manual_seed(0)
    lens = [1, 17, 64, 130, 3]
    cu = torch.tensor([0] + list(torch.tensor(lens).cumsum(0)), device=DEV, dtype=torch.int32)
    T = sum(lens)
    q = torch.randn(T, H, D, device=DEV, dtype=DT)
    k = torch.randn(T, KVH, D, device=DEV, dtype=DT)
    v = torch.randn(T, KVH, D, device=DEV, dtype=DT)
    out = prefill_attention(q, k, v, cu, max(lens))
    ref = prefill_attention_ref(q, k, v, cu)
    torch.testing.assert_close(out, ref, **TOL)


def test_reshape_and_cache_writes_expected_slots():
    T, KVH, D, BS, NB = 40, 8, 64, 16, 10
    k = torch.randn(T, KVH, D, device=DEV, dtype=DT)
    v = torch.randn(T, KVH, D, device=DEV, dtype=DT)
    kc = torch.zeros(NB, BS, KVH, D, device=DEV, dtype=DT)
    vc = torch.zeros_like(kc)
    slots = torch.randperm(NB * BS, device=DEV)[:T].to(torch.int64)
    reshape_and_cache(k, v, kc, vc, slots)
    assert torch.equal(kc.view(-1, KVH, D)[slots], k)
    assert torch.equal(vc.view(-1, KVH, D)[slots], v)


def test_prefill_then_paged_decode_is_consistent():
    """Attention of the last prompt token computed by the prefill kernel must equal
    the paged kernel reading the same K/V back out of the cache."""
    torch.manual_seed(1)
    H, KVH, D, BS, n = 32, 8, 128, 16, 70
    q = torch.randn(n, H, D, device=DEV, dtype=DT)
    k = torch.randn(n, KVH, D, device=DEV, dtype=DT)
    v = torch.randn(n, KVH, D, device=DEV, dtype=DT)
    cu = torch.tensor([0, n], device=DEV, dtype=torch.int32)
    full = prefill_attention(q, k, v, cu, n)
    nblk = -(-n // BS)
    kc = torch.zeros(nblk + 3, BS, KVH, D, device=DEV, dtype=DT)
    vc = torch.zeros_like(kc)
    table = torch.tensor([[6, 0, 3, 1, 4][:nblk]], device=DEV, dtype=torch.int32)   # scattered, distinct blocks
    pos = torch.arange(n, device=DEV)
    slots = (table[0][pos // BS].long() * BS + pos % BS)
    reshape_and_cache(k, v, kc, vc, slots)
    last = paged_attention(q[-1:].view(1, 1, H, D), kc, vc, table, torch.tensor([n], device=DEV, dtype=torch.int32))
    torch.testing.assert_close(last[0, 0], full[-1], **TOL)
