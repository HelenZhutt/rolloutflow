import multiprocessing as mp
import time

import numpy as np
import pytest

from rolloutflow.replay import PerActorReplay, ShardedReplay


def _write_shard(replay, actor):
    for offset in range(0, 200, 10):
        rows = np.zeros((10, 5))
        rows[:, 0] = time.monotonic()
        rows[:, 2] = actor * 1000 + np.arange(offset, offset + 10)
        rows[:, 3] = rows[:, 2]
        rows[:, 4] = actor
        replay.insert(rows, shard=actor)


def test_sharded_capacity_and_wrap():
    replay = ShardedReplay(mp.get_context("spawn"), 10, 5, 3)
    assert [ring.capacity for ring in replay.shards] == [4, 3, 3]
    for actor in range(3):
        rows = np.zeros((6, 5))
        rows[:, 0] = time.monotonic()
        rows[:, 2] = np.arange(6) + actor * 10
        rows[:, -1] = actor
        replay.insert(rows, shard=actor)
    assert replay.total() == 18
    assert replay.size() == 10


@pytest.mark.parametrize("native", [False, True])
def test_occupancy_weighted_sampling(native):
    replay = ShardedReplay(mp.get_context("spawn"), 1000, 5, 2, native=native)
    for actor, count in [(0, 300), (1, 100)]:
        rows = np.zeros((count, 5))
        rows[:, 0] = time.monotonic()
        rows[:, -1] = actor
        replay.insert(rows, shard=actor)
    sample = replay.sample(20000, np.random.default_rng(3))
    fraction = np.mean(sample[:, -1] == 0)
    assert 0.73 < fraction < 0.77


@pytest.mark.parametrize("native", [False, True])
def test_concurrent_shard_writes_and_reads(native):
    ctx = mp.get_context("spawn")
    replay = ShardedReplay(ctx, 128, 5, 4, native=native)
    workers = [ctx.Process(target=_write_shard, args=(replay, actor)) for actor in range(4)]
    for worker in workers:
        worker.start()
    rng = np.random.default_rng(9)
    while any(worker.is_alive() for worker in workers):
        if replay.size():
            sample = replay.sample(32, rng)
            assert np.all(sample[:, 2] == sample[:, 3])
        time.sleep(0.001)
    for worker in workers:
        worker.join(timeout=10)
    assert all(worker.exitcode == 0 for worker in workers)
    assert replay.total() == 800


def test_native_sharded_sampling_is_seed_deterministic():
    replay = ShardedReplay(mp.get_context("spawn"), 24, 5, 3, native=True)
    for actor in range(3):
        rows = np.zeros((actor + 2, 5))
        rows[:, 0] = time.monotonic()
        rows[:, 2] = actor * 10 + np.arange(actor + 2)
        rows[:, -1] = actor
        replay.insert(rows, shard=actor)
    left = replay.sample(256, np.random.default_rng(17))
    right = replay.sample(256, np.random.default_rng(17))
    np.testing.assert_array_equal(left, right)


def test_native_sharded_empty_rejected_without_leaking_locks():
    replay = ShardedReplay(mp.get_context("spawn"), 8, 5, 2, native=True)
    with pytest.raises(ValueError, match="empty"):
        replay.sample(4, np.random.default_rng(0))
    rows = np.zeros((2, 5))
    rows[:, 0] = time.monotonic()
    replay.insert(rows, shard=0)
    assert replay.sample(4, np.random.default_rng(0)).shape == (4, 5)


def test_per_actor_replay_and_profile():
    replay = PerActorReplay(mp.get_context("spawn"), 16, 5, 2)
    rows = np.zeros((4, 5))
    rows[:, 0] = time.monotonic()
    rows[:, -1] = 1
    replay.insert(rows, shard=1)
    assert replay.occupancies().tolist() == [0, 4]
    assert replay.sample(8, np.random.default_rng(0)).shape == (8, 5)
    profile = replay.profile()
    assert profile["shards"] == 2
    assert profile["lock_calls"] > 0


def test_sharded_snapshot_restore():
    ctx = mp.get_context("spawn")
    original = ShardedReplay(ctx, 12, 5, 2)
    rows = np.zeros((4, 5))
    rows[:, 0] = time.monotonic()
    rows[:, 2] = np.arange(4)
    original.insert(rows, shard=1)
    restored = ShardedReplay(ctx, 12, 5, 2)
    restored.restore(original.snapshot())
    assert restored.total() == 4
    assert set(restored.sample(100, np.random.default_rng(1))[:, 2]) == set(range(4))
