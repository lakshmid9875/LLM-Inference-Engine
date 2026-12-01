"""A request's mutable state while it moves through the engine."""
from __future__ import annotations

import enum
import itertools
from typing import Iterable, List, Optional, Sequence as Seq

from .config import SamplingParams


class SequenceStatus(enum.Enum):
    WAITING = "waiting"    # needs (re)prefill of all its tokens
    RUNNING = "running"    # KV for tokens[:-1] is cached, decoding
    FINISHED = "finished"


class Sequence:
    _ids = itertools.count()

    def __init__(self, prompt_token_ids: Seq[int], params: SamplingParams,
                 eos_token_ids: Iterable[int] = ()):
        self.seq_id = next(Sequence._ids)
        self.prompt_token_ids: List[int] = list(prompt_token_ids)
        self.output_token_ids: List[int] = []
        self.params = params
        self.block_table: List[int] = []
        self.status = SequenceStatus.WAITING
        self.finish_reason: Optional[str] = None
        stops = set(params.stop_token_ids)
        if not params.ignore_eos:
            stops |= set(eos_token_ids)
        self._stop_ids = stops

    # -- views -------------------------------------------------------------
    @property
    def token_ids(self) -> List[int]:
        return self.prompt_token_ids + self.output_token_ids

    @property
    def num_tokens(self) -> int:
        return len(self.prompt_token_ids) + len(self.output_token_ids)

    @property
    def last_token_id(self) -> int:
        return (self.output_token_ids or self.prompt_token_ids)[-1]

    @property
    def is_finished(self) -> bool:
        return self.status is SequenceStatus.FINISHED

    # -- mutation ----------------------------------------------------------
    def append_token(self, token_id: int) -> None:
        self.output_token_ids.append(token_id)
        if token_id in self._stop_ids:
            self._finish("stop")
        elif len(self.output_token_ids) >= self.params.max_tokens:
            self._finish("length")

    def append_tokens(self, token_ids: Iterable[int]) -> int:
        """Append until finished; returns how many tokens were kept."""
        n = 0
        for t in token_ids:
            if self.is_finished:
                break
            self.append_token(t)
            n += 1
        return n

    def _finish(self, reason: str) -> None:
        self.status = SequenceStatus.FINISHED
        self.finish_reason = reason
