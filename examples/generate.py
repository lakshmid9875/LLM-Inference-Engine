"""Minimal usage example.

    python examples/generate.py --model meta-llama/Llama-3.1-8B-Instruct
    python examples/generate.py --model meta-llama/Llama-3.1-8B-Instruct --draft-model meta-llama/Llama-3.2-1B-Instruct
"""
import argparse
import time

from nanoserve import EngineConfig, LLMEngine, SamplingParams

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--draft-model", default=None, help="enables speculative decoding")
ap.add_argument("--temperature", type=float, default=0.0)
args = ap.parse_args()

engine = LLMEngine(args.model, draft_model=args.draft_model, config=EngineConfig(max_model_len=2048))
prompts = [
    "Explain paged attention in two sentences.",
    "Write a Python function that merges two sorted lists.",
    "What is the capital of Australia, and why isn't it Sydney?",
]
params = SamplingParams(temperature=args.temperature, max_tokens=128)

t0 = time.perf_counter()
outputs = engine.generate(prompts, params)
dt = time.perf_counter() - t0

for p, o in zip(prompts, outputs):
    print(f"\n>>> {p}\n{o.text.strip()}")
n = sum(len(o.token_ids) for o in outputs)
print(f"\n{n} tokens in {dt:.2f}s ({n / dt:.1f} tok/s)")
if args.draft_model:
    print(f"speculative acceptance rate: {engine.stats.acceptance_rate:.1%}")
