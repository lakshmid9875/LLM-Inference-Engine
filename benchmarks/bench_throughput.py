"""Throughput benchmark: nanoserve vs. Hugging Face `generate`.

Identical synthetic workloads for both backends (seeded random prompts, fixed
output lengths, EOS ignored) so both produce exactly the same number of tokens.

    python benchmarks/bench_throughput.py --model meta-llama/Llama-3.1-8B-Instruct --backend nanoserve
    python benchmarks/bench_throughput.py --model meta-llama/Llama-3.1-8B-Instruct --backend nanoserve \
        --draft-model meta-llama/Llama-3.2-1B-Instruct
    python benchmarks/bench_throughput.py --model meta-llama/Llama-3.1-8B-Instruct --backend hf --hf-batch-size 8

Reported throughput counts only *requested* output tokens, so padding / early-finished
slots in HF's static batches are (correctly) not credited.
"""
import argparse
import json
import random
import time

import torch


def make_workload(n, in_len, out_len, variable, vocab, seed):
    rng = random.Random(seed)
    reqs = []
    for _ in range(n):
        il = rng.randint(in_len // 2, in_len) if variable else in_len
        ol = rng.randint(out_len // 2, out_len) if variable else out_len
        reqs.append(([rng.randrange(1000, vocab - 1000) for _ in range(il)], ol))
    return reqs


def bench_nanoserve(args, reqs):
    from nanoserve import EngineConfig, LLMEngine, SamplingParams

    cfg = EngineConfig(max_model_len=args.in_len + args.out_len + 16, max_num_seqs=args.max_num_seqs,
                       num_speculative_tokens=args.spec_k)
    eng = LLMEngine(args.model, draft_model=args.draft_model, config=cfg)
    mk = lambda ol: SamplingParams(temperature=0.0, max_tokens=ol, ignore_eos=True)
    eng.generate([reqs[0][0]], [mk(8)])                      # warm-up: triton JIT + cuda init
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    outs = eng.generate([r[0] for r in reqs], [mk(r[1]) for r in reqs])
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    extra = {"preemptions": eng.scheduler.num_preemptions}
    if args.draft_model:
        extra["spec_acceptance_rate"] = round(eng.stats.acceptance_rate, 3)
    return sum(len(o.token_ids) for o in outs), dt, extra


def bench_hf(args, reqs):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16).cuda().eval()
    pad = 0

    def run(batch):
        il = max(len(p) for p, _ in batch)
        ids = torch.full((len(batch), il), pad, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for i, (p, _) in enumerate(batch):                    # left-pad
            ids[i, il - len(p):] = torch.tensor(p)
            mask[i, il - len(p):] = 1
        n = max(o for _, o in batch)                          # static batching: run to the longest
        with torch.no_grad():
            model.generate(ids.cuda(), attention_mask=mask.cuda(), max_new_tokens=n, min_new_tokens=n,
                           do_sample=False, pad_token_id=pad)

    bs = args.hf_batch_size
    run(reqs[:1] if bs == 1 else reqs[:min(bs, len(reqs))])   # warm-up
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for i in range(0, len(reqs), bs):
        run(reqs[i:i + bs])
    torch.cuda.synchronize()
    return sum(o for _, o in reqs), time.perf_counter() - t0, {"hf_batch_size": bs}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--backend", choices=["nanoserve", "hf"], required=True)
    ap.add_argument("--draft-model", default=None)
    ap.add_argument("--spec-k", type=int, default=4)
    ap.add_argument("--num-requests", type=int, default=128)
    ap.add_argument("--in-len", type=int, default=256)
    ap.add_argument("--out-len", type=int, default=128)
    ap.add_argument("--variable-lengths", action="store_true",
                    help="sample lengths uniformly in [len/2, len] (realistic; favours continuous batching)")
    ap.add_argument("--max-num-seqs", type=int, default=64)
    ap.add_argument("--hf-batch-size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", default=None, help="append the result as a JSON line to this file")
    args = ap.parse_args()

    vocab = 128000 if "llama-3" in args.model.lower() else 32000
    reqs = make_workload(args.num_requests, args.in_len, args.out_len, args.variable_lengths, vocab, args.seed)
    fn = bench_nanoserve if args.backend == "nanoserve" else bench_hf
    tokens, secs, extra = fn(args, reqs)

    result = {"backend": args.backend, "model": args.model, "draft_model": args.draft_model,
              "num_requests": len(reqs), "output_tokens": tokens, "seconds": round(secs, 2),
              "tokens_per_second": round(tokens / secs, 1), "gpu": torch.cuda.get_device_name(0),
              "variable_lengths": args.variable_lengths, **extra}
    print(json.dumps(result, indent=2))
    if args.json:
        with open(args.json, "a") as f:
            f.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
