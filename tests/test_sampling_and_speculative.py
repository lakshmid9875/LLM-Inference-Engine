"""CPU tests. The key one checks that speculative rejection sampling is *exact*:
its output distribution must equal the target distribution, whatever the draft is."""
import pytest

torch = pytest.importorskip("torch")

from nanoserve.config import SamplingParams  # noqa: E402
from nanoserve.sampler import SamplingTensors, logits_to_probs, sample  # noqa: E402
from nanoserve.speculative import rejection_sample  # noqa: E402


def _st(params, V=8):
    return SamplingTensors.from_params(params, V, "cpu")


def test_greedy_is_argmax_and_one_hot():
    logits = torch.randn(4, 8)
    st = _st([SamplingParams(temperature=0)] * 4)
    assert torch.equal(sample(logits, st), logits.argmax(-1))
    assert torch.equal(logits_to_probs(logits, st).argmax(-1), logits.argmax(-1))


def test_top_k_and_top_p_filtering():
    logits = torch.tensor([[4.0, 3.0, 2.0, 1.0, 0.0, -1.0, -2.0, -3.0]])
    probs = logits_to_probs(logits, _st([SamplingParams(top_k=2)]))
    assert (probs > 0).sum() == 2 and torch.allclose(probs.sum(), torch.tensor(1.0))
    probs = logits_to_probs(logits, _st([SamplingParams(top_p=0.5)]))
    assert probs[0, 0] == 1.0 or (probs > 0).sum() <= 2   # nucleus keeps the top token(s) only


def test_mixed_greedy_and_sampled_rows():
    logits = torch.randn(2, 8)
    st = _st([SamplingParams(temperature=0), SamplingParams(temperature=1.0)])
    probs = logits_to_probs(logits, st)
    assert probs[0].max() == 1.0 and 0 < probs[1].max() < 1.0


@pytest.mark.parametrize("k", [1, 3])
def test_rejection_sampling_preserves_target_distribution(k):
    torch.manual_seed(0)
    V, N = 5, 200_000
    p = torch.softmax(torch.randn(k + 1, V) * 1.5, -1)     # target distributions (one per position)
    q = torch.softmax(torch.randn(k, V) * 1.5, -1)         # a deliberately *different* draft
    P = p[None].expand(N, -1, -1).contiguous()
    Q = q[None].expand(N, -1, -1).contiguous()
    d = torch.multinomial(Q.reshape(-1, V), 1).view(N, k)  # draft tokens sampled from q
    n_acc, final = rejection_sample(P, Q, d)
    # The first emitted token must be distributed exactly like p[0].
    first = torch.where(n_acc > 0, d[:, 0], final)
    freq = torch.bincount(first, minlength=V).float() / N
    assert torch.allclose(freq, p[0], atol=6e-3), (freq, p[0])


def test_rejection_sampling_greedy_semantics():
    V, k = 6, 3
    p = torch.nn.functional.one_hot(torch.tensor([[2, 4, 1, 5]]), V).float()   # target argmaxes
    q = torch.nn.functional.one_hot(torch.tensor([[2, 4, 3]]), V).float()      # draft agrees on 2, then misses
    n_acc, final = rejection_sample(p, q, torch.tensor([[2, 4, 3]]))
    assert n_acc.item() == 2 and final.item() == 1          # accepted 2, corrected the 3rd to target's argmax
    n_acc, final = rejection_sample(p, p[:, :k], torch.tensor([[2, 4, 1]]))
    assert n_acc.item() == 3 and final.item() == 5          # all accepted -> bonus token
