"""Continuous-batching scheduler with recompute-based preemption.

Every engine step the scheduler returns *either* a prefill batch (new / preempted
requests, packed up to a token budget) *or* a decode batch (every running
sequence advances). Finished sequences leave the batch and their KV blocks are
recycled immediately, so new requests join mid-flight instead of waiting for the
whole batch to drain (the key difference from static batching).

Pure Python: no torch import, so it is unit-testable on CPU.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Optional

from .block_allocator import BlockAllocator
from .sequence import Sequence, SequenceStatus
from .utils import cdiv


@dataclass
class ScheduledBatch:
    seqs: List[Sequence]
    is_prefill: bool


class Scheduler:
    def __init__(self, allocator: BlockAllocator, block_size: int, max_num_seqs: int,
                 max_num_batched_tokens: int, lookahead: int = 0, watermark: float = 0.01):
        self.allocator = allocator
        self.block_size = block_size
        self.max_num_seqs = max_num_seqs
        self.max_num_batched_tokens = max_num_batched_tokens
        self.lookahead = lookahead  # extra KV slots to reserve per decode step (speculative k)
        self.watermark_blocks = max(1, int(allocator.num_blocks * watermark))
        self.waiting: Deque[Sequence] = deque()
        self.running: List[Sequence] = []
        self.num_preemptions = 0

    # -- public ------------------------------------------------------------
    def add(self, seq: Sequence) -> None:
        self.waiting.append(seq)

    def has_unfinished(self) -> bool:
        return bool(self.waiting or self.running)

    def schedule(self) -> Optional[ScheduledBatch]:
        if self.waiting:
            batch = self._schedule_prefill()
            if batch is not None:
                return batch
        if self.running:
            return self._schedule_decode()
        return None

    def collect_finished(self) -> List[Sequence]:
        done = [s for s in self.running if s.is_finished]
        if done:
            for s in done:
                self._release(s)
            self.running = [s for s in self.running if not s.is_finished]
        return done

    # -- internals ---------------------------------------------------------
    def _schedule_prefill(self) -> Optional[ScheduledBatch]:
        admitted: List[Sequence] = []
        budget = 0
        while self.waiting and len(self.running) < self.max_num_seqs:
            seq = self.waiting[0]
            n = seq.num_tokens
            if admitted and budget + n > self.max_num_batched_tokens:
                break
            need = cdiv(n, self.block_size)
            reserve = self.watermark_blocks if self.running else 0
            if self.allocator.num_free - need < reserve:
                break
            self.waiting.popleft()
            self._allocate(seq, need)
            seq.status = SequenceStatus.RUNNING
            self.running.append(seq)
            admitted.append(seq)
            budget += n
        return ScheduledBatch(admitted, True) if admitted else None

    def _schedule_decode(self) -> Optional[ScheduledBatch]:
        queue: Deque[Sequence] = deque(self.running)   # oldest first
        batch: List[Sequence] = []
        while queue:
            seq = queue.popleft()
            extra = self._extra_blocks(seq)
            # Out of memory: evict the newest sequences (recompute later).
            while extra > self.allocator.num_free and queue:
                self._preempt(queue.pop())
            if extra > self.allocator.num_free:
                self._preempt(seq)
                continue
            self._allocate(seq, extra)
            batch.append(seq)
        self.running = batch
        return ScheduledBatch(batch, False) if batch else None

    def _extra_blocks(self, seq: Sequence) -> int:
        need = cdiv(seq.num_tokens + self.lookahead, self.block_size)
        return max(0, need - len(seq.block_table))

    def _allocate(self, seq: Sequence, n_blocks: int) -> None:
        for _ in range(n_blocks):
            seq.block_table.append(self.allocator.allocate())

    def _release(self, seq: Sequence) -> None:
        self.allocator.free(seq.block_table)
        seq.block_table = []

    def _preempt(self, seq: Sequence) -> None:
        """Drop the sequence's KV cache; it is re-prefilled (prompt + output so far) later."""
        self._release(seq)
        seq.status = SequenceStatus.WAITING
        self.waiting.appendleft(seq)
        self.num_preemptions += 1
