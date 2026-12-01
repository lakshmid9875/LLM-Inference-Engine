import pytest

from nanoserve.block_allocator import BlockAllocator, OutOfBlocksError


def test_allocate_and_free_roundtrip():
    a = BlockAllocator(4)
    blocks = [a.allocate() for _ in range(4)]
    assert sorted(blocks) == [0, 1, 2, 3]
    assert a.num_free == 0 and a.num_used == 4
    with pytest.raises(OutOfBlocksError):
        a.allocate()
    a.free(blocks[:2])
    assert a.num_free == 2


def test_double_free_is_rejected():
    a = BlockAllocator(2)
    b = a.allocate()
    a.free([b])
    with pytest.raises(ValueError):
        a.free([b])
