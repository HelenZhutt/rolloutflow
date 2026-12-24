import multiprocessing as mp
import os
import signal

import numpy as np
import pytest

from rolloutflow import kill_stress
from rolloutflow.locks import OwnedLock
from rolloutflow.replay import ReplayRing


def _die_holding(lock, record_owner):
    if record_owner:
        lock.acquire()
    else:
        lock._lock.acquire()  # Death between the semaphore and the pid store.
    os.kill(os.getpid(), signal.SIGKILL)


@pytest.mark.parametrize("record_owner", [True, False])
def test_abandoned_lock_is_recovered(record_owner):
    ctx = mp.get_context("spawn")
    lock = OwnedLock(ctx)
    process = ctx.Process(target=_die_holding, args=(lock, record_owner))
    process.start()
    process.join(10)
    assert process.exitcode == -signal.SIGKILL
    assert not lock._lock.acquire(timeout=0.05)
    assert lock.recover(process.pid, settle_s=0.05)
    with lock:
        pass


def test_recovery_leaves_a_live_holder_alone():
    lock = OwnedLock(mp.get_context("spawn"))
    lock.acquire()
    assert not lock.recover(dead_pid=2 ** 40)
    assert not lock._lock.acquire(block=False)
    lock.release()
    assert not lock.recover(dead_pid=2 ** 40)


@pytest.mark.parametrize("existing", [4, 10, 23])
def test_interrupted_insert_is_rolled_back(existing):
    ring = ReplayRing(mp.get_context("spawn"), 10, 4, producers=2)
    for i in range(existing):
        ring.insert(np.full((1, 4), float(i + 1)), producer=i % 2)
    before = [ring.committed_by(0), ring.committed_by(1)]
    # State left behind by a producer killed halfway through copying 3 rows.
    ring.lock.acquire()
    ring.lock._owner.value = 12345
    ring.intent.value = existing + 3
    data = ring.view()
    data[existing % 10, 2:] = -1
    data[(existing + 1) % 10, 2:3] = -1
    ring.producer_counts[1] += 3
    assert ring.recover(12345, producer=1)
    assert ring.total() == existing
    assert [ring.committed_by(0), ring.committed_by(1)] == before
    sample = ring.sample(500, np.random.default_rng(0))
    assert (sample[:, 2] > 0).all() and (sample[:, 2] == sample[:, 3]).all()


@pytest.mark.parametrize("architecture", ["global", "sharded"])
def test_random_sigkill_stress(architecture):
    result = kill_stress.run(architecture, rounds=10, seed=5)
    assert not result["reader_stuck"]
    assert result["rows_checked"] > 0
    assert result["torn_rows"] == result["counter_mismatches"] == 0
