"""nanoserve: a small, readable LLM inference engine.

Paged KV cache, continuous batching, speculative decoding and fused Triton
attention kernels, written from scratch on top of PyTorch.
"""
from importlib import import_module

__version__ = "0.1.0"

_LAZY = {
    "EngineConfig": "config",
    "SamplingParams": "config",
    "LLMEngine": "engine",
    "RequestOutput": "engine",
}


def __getattr__(name):  # lazy so CPU-only tooling can import submodules without torch/triton
    if name in _LAZY:
        return getattr(import_module(f".{_LAZY[name]}", __name__), name)
    raise AttributeError(name)


__all__ = list(_LAZY) + ["__version__"]
