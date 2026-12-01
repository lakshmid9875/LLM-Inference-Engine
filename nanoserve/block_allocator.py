"""Free-list allocator for fixed-size KV-cache blocks (pure Python)."""
from __future__ import annotations

from collections import deque
from typing import Iterable


class OutOfBlocksError(RuntimeError):
    pass


class BlockAllocator:
    def __init__(self, num_blocks: int):
        if num_blocks <= 0:
            raise ValueError("num_blocks must be positive")
        self.num_blocks = num_blocks
        self._free = deque(range(num_blocks))
        self._is_free = [True] * num_blocks

    @property
    def num_free(self) -> int:
        return len(self._free)

    @property
    def num_used(self) -> int:
        return self.num_blocks - len(self._free)

    def allocate(self) -> int:
        if not self._free:
            raise OutOfBlocksError("no free KV-cache blocks")
        b = self._free.popleft()
        self._is_free[b] = False
        return b

    def free(self, blocks: Iterable[int]) -> None:
        for b in blocks:
            if self._is_free[b]:
                raise ValueError(f"double free of block {b}")
            self._is_free[b] = True
            self._free.append(b)
