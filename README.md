# nanoserve

A small, readable **LLM inference engine written from scratch** in Python, PyTorch and
[OpenAI Triton](https://github.com/triton-lang/triton). It implements the core ideas behind
modern serving systems such as vLLM in ~1.3k lines you can read in an afternoon:

| Feature | Where |
|---|---|
| **Paged KV cache** (block tables, no contiguous reservation, no per-request max-length waste) | [`kv_cache.py`](nanoserve/kv_cache.py), [`block_allocator.py`](nanoserve/block_allocator.py) |
| **Continuous batching** (requests join/leave the batch every step; recompute preemption under memory pressure) | [`scheduler.py`](nanoserve/scheduler.py) |
| **Speculative decoding** (draft model + exact rejection sampling, shared block tables) | [`speculative.py`](nanoserve/speculative.py), [`engine.py`](nanoserve/engine.py) |
| **Fused Triton attention kernels** (varlen causal flash-attention for prefill, paged GQA attention for decode / verify, KV-cache scatter) | [`kernels/`](nanoserve/kernels) |
| Llama-family model (GQA, RoPE incl. Llama-3.1 scaling, fused QKV / gate-up projections), loads HF safetensors | [`model.py`](nanoserve/model.py), [`loader.py`](nanoserve/loader.py) |
| Batched sampling (greedy / temperature / top-k / top-p, per-request) | [`sampler.py`](nanoserve/sampler.py) |

Only the *tokenizer* comes from `transformers`; the model, cache, scheduler, sampler and kernels are all here.

## Architecture

```
            add_request()                        step()  (called in a loop)
 prompts ───────────────▶ ┌───────────┐  schedule  ┌─────────────┐
                          │ Scheduler │──────────▶ │ ModelRunner │ builds slot mappings / block tables
                          │ waiting / │            └──────┬──────┘
                          │ running   │                   ▼
                          └─────▲─────┘        ┌────────────────────────┐
              free blocks on    │              │ LlamaForCausalLM       │
              finish / preempt  │              │  ├─ reshape_and_cache  │ Triton: scatter K,V into pages
                          ┌─────┴─────┐        │  ├─ prefill_attention  │ Triton: varlen causal flash-attn
                          │ Block     │        │  └─ paged_attention    │ Triton: GQA, reads via block table
                          │ Allocator │        └───────────┬────────────┘
                          └───────────┘                    ▼
                                              Sampler / speculative verifier ──▶ new tokens
```

Each engine step is either a **prefill step** (new or preempted requests packed into one varlen batch under a token
budget) or a **decode step** (every running sequence advances by one token, or by up to `k+1` with speculation).
Finished sequences release their KV blocks immediately, so waiting requests are admitted as soon as memory frees up.

## Design notes

**Paged KV cache.** Every layer stores K and V as `[num_blocks, block_size, kv_heads, head_dim]`. A sequence owns a
*block table*; token `i` lives in slot `block_table[i // B] * B + i % B`. Blocks are allocated lazily as a sequence grows,
so memory is bounded by tokens actually generated rather than by `max_model_len × batch`. The number of blocks is
derived from free GPU memory at start-up.

**One attention kernel for decode, verification and draft catch-up.** `paged_attention` handles `Q_LEN` query tokens per
sequence against `context_len` cached tokens. A program is launched per *(sequence, KV head)*; the `GROUP` query heads that
share a KV head (grouped-query attention) and the `Q_LEN` query positions are stacked into the M dimension of a single
tensor-core `tl.dot`, so each K/V page is read from HBM once and reused. Softmax is online (flash-attention style) and the
causal mask is positional (`query i` of a sequence with context `ctx` is at position `ctx - Q_LEN + i`). `Q_LEN = 1` is plain
decode; `Q_LEN = k + 1` verifies speculative tokens; `Q_LEN = 2` is the draft model's catch-up step.

**Speculative decoding.** A small draft model proposes `k` tokens; the target verifies them all in *one* forward pass and
keeps the longest accepted prefix plus one extra token, using the exact rejection-sampling scheme of
[Leviathan et al.](https://arxiv.org/abs/2211.17192) / [Chen et al.](https://arxiv.org/abs/2302.01318): the output distribution is
identical to sampling from the target alone (verified statistically in
[`tests/test_sampling_and_speculative.py`](tests/test_sampling_and_speculative.py)). Draft and target share **one set of block
tables** (separate cache tensors, same block ids), so memory accounting and preemption stay trivial. Rejected draft tokens need
no cache rollback: they sit past the sequence length and are overwritten / masked.

**Preemption by recomputation.** If the cache is full when a running sequence needs another block, the newest sequences are
evicted, their blocks returned, and they are re-prefilled (prompt + tokens generated so far) once memory frees up.

## Install

```bash
git clone https://github.com/<you>/nanoserve && cd nanoserve
pip install -e ".[dev]"      # needs a CUDA GPU (Ampere or newer recommended) for the engine itself
```

## Usage

```python
from nanoserve import LLMEngine, EngineConfig, SamplingParams

engine = LLMEngine("meta-llama/Llama-3.1-8B-Instruct", config=EngineConfig(max_model_len=4096))
outs = engine.generate(
    ["Explain paged attention in two sentences."],
    SamplingParams(temperature=0.0, max_tokens=128),
)
print(outs[0].text)

# Speculative decoding: pass a smaller model that shares the target's tokenizer.
engine = LLMEngine("meta-llama/Llama-3.1-8B-Instruct",
                   draft_model="meta-llama/Llama-3.2-1B-Instruct",
                   config=EngineConfig(num_speculative_tokens=4))
```

Lower-level control: `engine.add_request(...)` + `engine.step()` let you drive the loop yourself (e.g. to stream or to add
requests while others are mid-generation).

Supported: Llama-architecture models without attention bias (Llama 2 / 3 / 3.1 / 3.2, TinyLlama, ...), `head_dim` in {64, 128}.

## Benchmarks

[`benchmarks/bench_throughput.py`](benchmarks/bench_throughput.py) runs the same seeded synthetic workload through nanoserve and
Hugging Face `generate` (static batches, left-padded, run to the longest request in each batch). Only *requested* output tokens
are counted, so wasted padding steps in the HF baseline are not credited to either side.

```bash
M=meta-llama/Llama-3.1-8B-Instruct
python benchmarks/bench_throughput.py --model $M --backend hf        --hf-batch-size 8 --variable-lengths --json results.jsonl
python benchmarks/bench_throughput.py --model $M --backend nanoserve                   --variable-lengths --json results.jsonl
python benchmarks/bench_throughput.py --model $M --backend nanoserve --draft-model meta-llama/Llama-3.2-1B-Instruct \
                                       --variable-lengths --json results.jsonl
```

**Results** *(fill in from your own runs; include GPU, driver, torch / triton versions and the exact command)*

| Backend | GPU | Workload | Output tok/s | Speed-up vs HF |
|---|---|---|---|---|
| Hugging Face `generate` (bs=8) | | | | 1.0x |
| nanoserve | | | | |
| nanoserve + speculative (k=4) | | | | |

Notes for honest numbers: report the HF batch size you used, state whether lengths were fixed or variable (continuous batching helps
most when they vary), and for speculative decoding report the acceptance rate printed in the JSON. Speculative decoding helps at low
batch sizes and can hurt at high ones, because the verify step is no longer memory-bound.

## Tests

```bash
pytest -q                                   # CPU: allocator, scheduler, sampler, exactness of rejection sampling
pytest tests/test_kernels.py                # GPU: Triton kernels vs. PyTorch reference (GQA, scattered blocks, varlen)
NANOSERVE_TEST_MODEL=TinyLlama/TinyLlama-1.1B-Chat-v1.0 pytest tests/test_engine_e2e.py -s   # GPU + model
```

## Limitations / roadmap

- No prefix caching / copy-on-write block sharing, no chunked prefill (prompts are prefilled whole, within `max_num_batched_tokens`).
- Decode attention is not split along the KV axis (flash-decoding), so very long contexts at tiny batch sizes under-utilise the GPU.
- No CUDA-graph capture of the decode step, so Python / launch overhead is visible for small models.
- Single GPU, no tensor parallelism, no quantisation, Llama-architecture only.
- Speculative decoding uses a separate draft model (no Medusa / EAGLE heads, no tree verification).

## References

Kwon et al., *Efficient Memory Management for LLM Serving with PagedAttention* (2023) · Dao et al., *FlashAttention* (2022) ·
Leviathan et al., *Fast Inference from Transformers via Speculative Decoding* (2023) · Chen et al., *Accelerating LLM Decoding with
Speculative Sampling* (2023) · Yu et al., *Orca: continuous batching* (2022) · [vLLM](https://github.com/vllm-project/vllm) ·
[Triton tutorials](https://triton-lang.org/main/getting-started/tutorials/).

## License

MIT
