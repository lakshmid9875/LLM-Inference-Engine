from nanoserve.block_allocator import BlockAllocator
from nanoserve.config import SamplingParams
from nanoserve.scheduler import Scheduler
from nanoserve.sequence import Sequence
from nanoserve.utils import cdiv

BS = 16


def make_seq(prompt_len, max_tokens=8):
    return Sequence(list(range(prompt_len)), SamplingParams(max_tokens=max_tokens, ignore_eos=True))


def make_sched(num_blocks=64, max_seqs=8, budget=256, lookahead=0):
    alloc = BlockAllocator(num_blocks)
    return Scheduler(alloc, BS, max_seqs, budget, lookahead=lookahead), alloc


def test_prefill_then_decode_allocates_blocks_lazily():
    sched, alloc = make_sched()
    s = make_seq(20)
    sched.add(s)
    b = sched.schedule()
    assert b.is_prefill and b.seqs == [s]
    assert len(s.block_table) == cdiv(20, BS)
    s.append_token(1)                       # prefill samples the first token
    for _ in range(30):                     # decode keeps the block table just big enough
        b = sched.schedule()
        assert not b.is_prefill
        assert len(s.block_table) == cdiv(s.num_tokens, BS)
        s.append_token(1)


def test_prefill_respects_token_budget_and_seq_limit():
    sched, _ = make_sched(budget=100, max_seqs=2)
    seqs = [make_seq(60), make_seq(60), make_seq(10)]
    for s in seqs:
        sched.add(s)
    b = sched.schedule()
    assert b.is_prefill and b.seqs == [seqs[0]]          # 60 + 60 > 100
    for s in b.seqs:
        s.append_token(0)
    b = sched.schedule()                                  # waiting seqs get priority over decode
    assert b.is_prefill and b.seqs == [seqs[1]]
    for s in b.seqs:
        s.append_token(0)
    b = sched.schedule()                                  # max_num_seqs reached -> decode
    assert not b.is_prefill and len(b.seqs) == 2


def test_continuous_batching_new_request_joins_running_batch():
    sched, _ = make_sched()
    a = make_seq(10, max_tokens=50)
    sched.add(a)
    sched.schedule(); a.append_token(0)
    for _ in range(3):
        assert not sched.schedule().is_prefill
        a.append_token(0)
    late = make_seq(10)
    sched.add(late)                                       # arrives while `a` is mid-generation
    b = sched.schedule()
    assert b.is_prefill and b.seqs == [late]
    late.append_token(0)
    b = sched.schedule()
    assert not b.is_prefill and set(b.seqs) == {a, late}


def test_finished_sequences_free_blocks_immediately():
    sched, alloc = make_sched(num_blocks=8)
    s = make_seq(40, max_tokens=2)
    sched.add(s)
    sched.schedule()
    assert alloc.num_used == 3
    s.append_token(0); s.append_token(0)                  # hits max_tokens
    assert s.is_finished and s.finish_reason == "length"
    assert sched.collect_finished() == [s]
    assert alloc.num_used == 0 and not sched.has_unfinished()


def test_preemption_evicts_newest_and_recomputes():
    # 8 blocks. Two 40-token prompts take 3 blocks each (6 total). Both then grow;
    # when `old` needs a 5th block and the pool is empty, the NEWEST sequence is evicted.
    sched, alloc = make_sched(num_blocks=8, max_seqs=4)
    old, new = make_seq(40, max_tokens=200), make_seq(40, max_tokens=200)
    sched.add(old); sched.add(new)
    b = sched.schedule()
    assert b.is_prefill and b.seqs == [old, new]
    for s in b.seqs:
        s.append_token(0)

    for _ in range(100):
        b = sched.schedule()
        assert not b.is_prefill
        for s in b.seqs:
            s.append_token(0)
        if sched.num_preemptions:
            break

    assert sched.num_preemptions == 1
    assert new.status.value == "waiting" and new.block_table == []
    assert sched.waiting[0] is new                       # re-queued at the front
    assert b.seqs == [old]                               # the older request keeps running
    assert len(old.block_table) == cdiv(old.num_tokens, BS)
    assert alloc.num_used == len(old.block_table)        # victim's blocks really were returned
    # Once memory frees up, the victim is re-prefilled with prompt + the output it had so far.
    old.params.max_tokens = old.num_tokens - 40          # force `old` to finish
    old.append_token(0)
    sched.collect_finished()
    b = sched.schedule()
    assert b.is_prefill and b.seqs == [new]
    assert len(new.block_table) == cdiv(new.num_tokens, BS)


def test_speculative_lookahead_reserves_extra_slots():
    sched, _ = make_sched(lookahead=4)
    s = make_seq(16)                                      # exactly one block
    sched.add(s)
    sched.schedule(); s.append_token(0)                   # 17 tokens
    sched.schedule()
    assert len(s.block_table) == cdiv(17 + 4, BS)          # room for the k draft tokens + bonus


def test_stop_token_and_append_tokens_truncation():
    s = Sequence([1, 2, 3], SamplingParams(max_tokens=10), eos_token_ids=[99])
    kept = s.append_tokens([5, 6, 99, 7, 8])              # tokens after EOS are discarded
    assert kept == 3 and s.output_token_ids == [5, 6, 99] and s.finish_reason == "stop"
