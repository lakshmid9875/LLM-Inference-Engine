"""Configuration dataclasses. Intentionally free of torch imports."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import List, Optional, Tuple


@dataclass
class ModelConfig:
    """Llama-family architecture hyper-parameters (read from a HF config.json)."""

    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    rms_norm_eps: float
    rope_theta: float
    max_position_embeddings: int
    tie_word_embeddings: bool = False
    rope_scaling: Optional[dict] = None
    eos_token_ids: List[int] = field(default_factory=list)

    @classmethod
    def from_json(cls, path: str) -> "ModelConfig":
        with open(path) as f:
            c = json.load(f)
        heads = c["num_attention_heads"]
        eos = c.get("eos_token_id", [])
        if isinstance(eos, int):
            eos = [eos]
        return cls(
            vocab_size=c["vocab_size"],
            hidden_size=c["hidden_size"],
            intermediate_size=c["intermediate_size"],
            num_layers=c["num_hidden_layers"],
            num_heads=heads,
            num_kv_heads=c.get("num_key_value_heads", heads),
            head_dim=c.get("head_dim") or c["hidden_size"] // heads,
            rms_norm_eps=c.get("rms_norm_eps", 1e-5),
            rope_theta=c.get("rope_theta", 10000.0),
            max_position_embeddings=c.get("max_position_embeddings", 4096),
            tie_word_embeddings=c.get("tie_word_embeddings", False),
            rope_scaling=c.get("rope_scaling"),
            eos_token_ids=list(eos),
        )


@dataclass
class EngineConfig:
    block_size: int = 16                    # tokens per KV-cache block (power of two, >= 16)
    num_gpu_blocks: Optional[int] = None    # None -> sized from free memory
    gpu_memory_utilization: float = 0.90
    max_num_seqs: int = 64                  # max concurrently running sequences
    max_num_batched_tokens: int = 4096      # prefill token budget per step
    max_model_len: int = 4096
    dtype: str = "bfloat16"
    num_speculative_tokens: int = 4         # only used when a draft model is given
    device: str = "cuda"
    seed: int = 0


@dataclass
class SamplingParams:
    temperature: float = 1.0                # <= 0 means greedy
    top_p: float = 1.0
    top_k: int = -1                         # <= 0 disables
    max_tokens: int = 128
    ignore_eos: bool = False
    stop_token_ids: Tuple[int, ...] = ()
