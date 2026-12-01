"""Load HF-format Llama safetensors checkpoints into our fused-projection model."""
from __future__ import annotations

import glob
import os
import re
from typing import Tuple

import torch
from safetensors import safe_open

from .config import ModelConfig
from .model import LlamaForCausalLM, RotaryEmbedding

_QKV = re.compile(r"^(layers\.\d+\.self_attn)\.([qkv])_proj\.weight$")
_GATE_UP = re.compile(r"^(layers\.\d+\.mlp)\.(gate|up)_proj\.weight$")


def resolve_model_path(name_or_path: str) -> str:
    if os.path.isdir(name_or_path):
        return name_or_path
    from huggingface_hub import snapshot_download
    return snapshot_download(name_or_path, allow_patterns=["*.json", "*.safetensors", "tokenizer.model"])


def load_model(path: str, dtype: torch.dtype, device, rope_len: int) -> Tuple[LlamaForCausalLM, ModelConfig]:
    cfg = ModelConfig.from_json(os.path.join(path, "config.json"))

    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        with torch.device("meta"):
            model = LlamaForCausalLM(cfg)
    finally:
        torch.set_default_dtype(prev_dtype)
    model.to_empty(device=device)

    params = dict(model.named_parameters())
    expected = {n: (3 if "qkv_proj" in n else 2 if "gate_up_proj" in n else 1) for n in params}
    seen = {n: 0 for n in params}
    q_rows = cfg.num_heads * cfg.head_dim
    kv_rows = cfg.num_kv_heads * cfg.head_dim
    qkv_slices = {"q": (0, q_rows), "k": (q_rows, q_rows + kv_rows), "v": (q_rows + kv_rows, q_rows + 2 * kv_rows)}
    gu_slices = {"gate": (0, cfg.intermediate_size), "up": (cfg.intermediate_size, 2 * cfg.intermediate_size)}

    files = sorted(glob.glob(os.path.join(path, "*.safetensors")))
    if not files:
        raise FileNotFoundError(f"no .safetensors files in {path}")
    for f in files:
        with safe_open(f, framework="pt", device=str(device)) as sf:
            for name in sf.keys():
                n = name[len("model."):] if name.startswith("model.") else name
                if "rotary_emb" in n or (n == "lm_head.weight" and cfg.tie_word_embeddings):
                    continue
                t = sf.get_tensor(name)
                if (m := _QKV.match(n)):
                    target, (lo, hi) = f"{m[1]}.qkv_proj.weight", qkv_slices[m[2]]
                    params[target].data[lo:hi].copy_(t)
                elif (m := _GATE_UP.match(n)):
                    target, (lo, hi) = f"{m[1]}.gate_up_proj.weight", gu_slices[m[2]]
                    params[target].data[lo:hi].copy_(t)
                elif n in params:
                    target = n
                    params[n].data.copy_(t)
                else:
                    raise KeyError(f"unexpected checkpoint tensor: {name}")
                seen[target] += 1

    missing = [n for n in params if seen[n] != expected[n]]
    if missing:
        raise RuntimeError(f"checkpoint is missing weights for: {missing[:5]}{'...' if len(missing) > 5 else ''}")

    model.rope = RotaryEmbedding(cfg, rope_len, device)
    return model.eval(), cfg
