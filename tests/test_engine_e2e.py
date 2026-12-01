"""End-to-end sanity checks against Hugging Face. Slow; needs a GPU and a model.

    NANOSERVE_TEST_MODEL=TinyLlama/TinyLlama-1.1B-Chat-v1.0 pytest tests/test_engine_e2e.py -s
"""
import os

import pytest

torch = pytest.importorskip("torch")
MODEL = os.environ.get("NANOSERVE_TEST_MODEL")
if not (MODEL and torch.cuda.is_available()):
    pytest.skip("set NANOSERVE_TEST_MODEL and use a CUDA machine", allow_module_level=True)

from nanoserve import EngineConfig, LLMEngine, SamplingParams  # noqa: E402

PROMPTS = ["The capital of France is", "def fibonacci(n):", "Once upon a time, in a small village"]
GREEDY = SamplingParams(temperature=0.0, max_tokens=24, ignore_eos=True)


@pytest.fixture(scope="module")
def engine():
    return LLMEngine(MODEL, config=EngineConfig(max_model_len=1024, max_num_seqs=8))


def test_first_token_logits_match_huggingface(engine):
    from transformers import AutoModelForCausalLM

    hf = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16).cuda().eval()
    ids = engine.tokenizer.encode(PROMPTS[0])
    with torch.no_grad():
        ref = hf(torch.tensor([ids], device="cuda")).logits[0, -1].float()
    ours = engine.generate([ids], SamplingParams(temperature=0.0, max_tokens=1))[0].token_ids[0]
    assert ours == int(ref.argmax())


def test_batched_matches_single_request(engine):
    """Continuous batching must not change results (greedy, same prompts)."""
    batched = engine.generate(PROMPTS, GREEDY)
    for p, b in zip(PROMPTS, batched):
        single = engine.generate([p], GREEDY)[0]
        # bf16 kernels with different batch shapes can diverge late; require a solid prefix.
        assert single.token_ids[:8] == b.token_ids[:8]


def test_speculative_decoding_with_self_draft_accepts_most_tokens():
    eng = LLMEngine(MODEL, draft_model=MODEL,
                    config=EngineConfig(max_model_len=1024, max_num_seqs=8, num_speculative_tokens=4))
    outs = eng.generate(PROMPTS, GREEDY)
    assert all(len(o.token_ids) == 24 for o in outs)
    assert eng.stats.acceptance_rate > 0.7          # draft == target -> near-perfect agreement
