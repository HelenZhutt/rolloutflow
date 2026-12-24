"""Process-shared replay buffers with contention instrumentation.

``ReplayRing`` is the conservative global-lock baseline. ``ShardedReplay``
partitions both storage and synchronization; sampling chooses shards in
proportion to their current occupancy so that every committed row has the same
probability of being selected.
"""
import ctypes
import time

import numpy as np

from .locks import OwnedLock


class ReplayRing:
    """A fixed-capacity process-shared ring protected by one mutex."""

    def __init__(self, ctx, capacity, width, native=False, producers=1):
        if capacity <= 0 or width < 3 or producers <= 0:
            raise ValueError("positive capacity, producers and width >= 3 required")
        self.capacity = int(capacity)
        self.width = int(width)
        self.native = native
        if native:
            from . import _native
        self.storage = ctx.RawArray(ctypes.c_double, self.capacity * self.width)
        self.count = ctx.RawValue(ctypes.c_longlong, 0)
        # Write-ahead marker: equal to ``count`` whenever the ring is consistent
        # and ahead of it while rows are being copied.
        self.intent = ctx.RawValue(ctypes.c_longlong, 0)
        self.producers = int(producers)
        self.producer_counts = ctx.RawArray(ctypes.c_longlong, self.producers)
        self.lock = OwnedLock(ctx)
        self.wait_ns = ctx.RawValue(ctypes.c_longlong, 0)
        self.hold_ns = ctx.RawValue(ctypes.c_longlong, 0)
        self.copy_ns = ctx.RawValue(ctypes.c_longlong, 0)
        self.lock_calls = ctx.RawValue(ctypes.c_longlong, 0)
        self.sample_wait_ns = ctx.RawValue(ctypes.c_longlong, 0)

    def view(self):
        return np.frombuffer(self.storage, dtype=np.float64).reshape(self.capacity, self.width)

    def _acquire(self, sampling=False):
        before = time.perf_counter_ns()
        self.lock.acquire()
        acquired = time.perf_counter_ns()
        self.wait_ns.value += acquired - before
        self.lock_calls.value += 1
        if sampling:
            self.sample_wait_ns.value += acquired - before
        return acquired

    def _release(self, acquired):
        self.hold_ns.value += time.perf_counter_ns() - acquired
        self.lock.release()

    def total(self):
        acquired = self._acquire()
        try:
            return self.count.value
        finally:
            self._release(acquired)

    def size(self):
        return min(self.total(), self.capacity)

    def committed_by(self, producer):
        """Rows ever committed by one producer, including overwritten ones."""
        return int(self.producer_counts[producer % self.producers])

    def insert(self, rows, shard=None, producer=0):
        del shard
        rows = np.array(rows, dtype=np.float64, order="C", copy=True)
        if rows.ndim != 2 or rows.shape[1] != self.width or len(rows) == 0:
            raise ValueError("expected nonempty 2D batch of matching width")
        n = len(rows)
        acquired = self._acquire()
        try:
            rows[:, 1] = time.monotonic()
            delays = (rows[:, 1] - rows[:, 0]) * 1000
            keep = rows[-self.capacity:]
            start = (self.count.value + n - len(keep)) % self.capacity
            committed = self.count.value
            self.intent.value = committed + n
            before_copy = time.perf_counter_ns()
            data = self.view()
            if self.native:
                from . import _native
                _native.write_rows(data, keep, start)
            else:
                first = min(len(keep), self.capacity - start)
                data[start:start + first] = keep[:first]
                data[:len(keep) - first] = keep[first:]
            self.copy_ns.value += time.perf_counter_ns() - before_copy
            self.producer_counts[producer % self.producers] += n
            self.count.value = committed + n
            return delays
        finally:
            self._release(acquired)

    def sample(self, batch_size, rng):
        if batch_size <= 0:
            raise ValueError("positive batch size required")
        acquired = self._acquire(sampling=True)
        try:
            size = min(self.count.value, self.capacity)
            if size == 0:
                raise ValueError("cannot sample empty buffer")
            ids = rng.integers(0, size, size=batch_size, dtype=np.int64)
            before_copy = time.perf_counter_ns()
            data = self.view()
            if self.native:
                from . import _native
                result = _native.sample_rows(data, ids)
            else:
                result = data[ids]
            self.copy_ns.value += time.perf_counter_ns() - before_copy
            return result
        finally:
            self._release(acquired)

    def profile(self):
        """Return cumulative contention counters without taking the mutex."""
        return {
            "lock_calls": int(self.lock_calls.value),
            "lock_wait_ms": self.wait_ns.value / 1e6,
            "lock_hold_ms": self.hold_ns.value / 1e6,
            "copy_ms": self.copy_ns.value / 1e6,
            "sample_wait_ms": self.sample_wait_ns.value / 1e6,
        }

    def snapshot(self):
        """Copy a self-consistent replay image for checkpointing."""
        acquired = self._acquire()
        try:
            return {
                "kind": "ring", "capacity": self.capacity, "width": self.width,
                "count": int(self.count.value), "data": self.view().copy(),
                "producer_counts": list(self.producer_counts),
            }
        finally:
            self._release(acquired)

    def restore(self, snapshot):
        if (snapshot.get("kind") != "ring" or snapshot.get("capacity") != self.capacity
                or snapshot.get("width") != self.width):
            raise ValueError("checkpoint replay shape does not match configuration")
        data = np.asarray(snapshot["data"], dtype=np.float64)
        if data.shape != (self.capacity, self.width):
            raise ValueError("invalid checkpoint replay data")
        acquired = self._acquire()
        try:
            count = int(snapshot["count"])
            producer_counts = snapshot.get("producer_counts", [count])
            if len(producer_counts) > self.producers:
                raise ValueError("checkpoint producer count does not match configuration")
            self.view()[:] = data
            self.producer_counts[:] = (list(producer_counts)
                                       + [0] * (self.producers - len(producer_counts)))
            self.intent.value = count
            self.count.value = count
        finally:
            self._release(acquired)

    def recover(self, dead_pid, producer):
        """Undo an insert interrupted by the death of *producer*.

        Returns True if the lock had been abandoned. Rows that were being
        overwritten may be torn; the visible ones are replaced by copies of
        intact rows, so readers never observe a partial transition and the
        committed count is unchanged.
        """
        return self.lock.recover(dead_pid, lambda: self._repair(producer))

    def _repair(self, producer):
        count = self.count.value
        interrupted = self.intent.value - count
        if interrupted > 0:
            touched = min(interrupted, self.capacity)
            start = (count + interrupted - touched) % self.capacity
            slots = (start + np.arange(touched)) % self.capacity
            visible = min(count, self.capacity)
            torn = slots[slots < visible]
            if len(torn):
                intact = np.setdiff1d(np.arange(visible), slots)
                if not len(intact):
                    raise RuntimeError("interrupted insert overwrote the entire shard")
                data = self.view()
                data[torn] = data[np.resize(intact, len(torn))]
            self.intent.value = count
        index = producer % self.producers
        others = sum(self.producer_counts) - self.producer_counts[index]
        self.producer_counts[index] = count - others

    def reset_profile(self):
        self.lock.acquire()
        try:
            self.wait_ns.value = 0
            self.hold_ns.value = 0
            self.copy_ns.value = 0
            self.lock_calls.value = 0
            self.sample_wait_ns.value = 0
        finally:
            self.lock.release()


class ShardedReplay:
    """Replay storage split across independently locked rings."""

    def __init__(self, ctx, capacity, width, shards, native=False, producers=1):
        if shards <= 0 or shards > capacity:
            raise ValueError("shards must be in [1, capacity]")
        self.capacity = int(capacity)
        self.width = int(width)
        self.num_shards = int(shards)
        self.native = bool(native)
        if self.native:
            from . import _native
        base, extra = divmod(self.capacity, self.num_shards)
        self.shards = [ReplayRing(ctx, base + (i < extra), width, native=native,
                                  producers=producers)
                       for i in range(self.num_shards)]

    def _index(self, shard):
        if shard is None:
            raise ValueError("sharded insert requires a shard id")
        return int(shard) % self.num_shards

    def insert(self, rows, shard=None, producer=0):
        return self.shards[self._index(shard)].insert(rows, producer=producer)

    def committed_by(self, producer):
        return sum(ring.committed_by(producer) for ring in self.shards)

    def recover(self, dead_pid, producer):
        return any([ring.recover(dead_pid, producer) for ring in self.shards])

    def totals(self):
        return np.asarray([ring.total() for ring in self.shards], dtype=np.int64)

    def occupancies(self):
        return np.asarray([ring.size() for ring in self.shards], dtype=np.int64)

    def total(self):
        return int(self.totals().sum())

    def size(self):
        return int(self.occupancies().sum())

    def sample(self, batch_size, rng):
        if batch_size <= 0:
            raise ValueError("positive batch size required")
        if self.native:
            return self._sample_native(batch_size, rng)
        sizes = self.occupancies()
        available = int(sizes.sum())
        if available == 0:
            raise ValueError("cannot sample empty buffer")
        allocations = rng.multinomial(batch_size, sizes / available)
        pieces = [ring.sample(int(n), rng) for ring, n in zip(self.shards, allocations) if n]
        result = np.concatenate(pieces, axis=0)
        rng.shuffle(result)
        return result

    def _sample_native(self, batch_size, rng):
        """Plan a global weighted sample and gather it shard by shard.

        C++ groups selections by shard and provides final output positions.
        Holding only one shard lock at a time preserves producer concurrency;
        each copied row is consistent, while occupancy remains the same
        short-lived snapshot semantics as the Python implementation.
        """
        shard_uniforms = rng.random(batch_size)
        row_uniforms = rng.random(batch_size)
        sizes = self.occupancies()
        if not sizes.any():
            raise ValueError("cannot sample empty buffer")
        from . import _native
        offsets, rows, positions = _native.make_sample_plan(
            sizes, shard_uniforms, row_uniforms
        )
        result = np.empty((batch_size, self.width), dtype=np.float64)
        for shard_id, ring in enumerate(self.shards):
            begin, end = int(offsets[shard_id]), int(offsets[shard_id + 1])
            if begin == end:
                continue
            acquired = ring._acquire(sampling=True)
            try:
                before_copy = time.perf_counter_ns()
                _native.gather_rows_into(
                    ring.view(), rows[begin:end], result, positions[begin:end]
                )
                ring.copy_ns.value += time.perf_counter_ns() - before_copy
            finally:
                ring._release(acquired)
        return result

    def profile(self):
        profiles = [ring.profile() for ring in self.shards]
        result = {key: sum(p[key] for p in profiles) for key in profiles[0]}
        result["shards"] = self.num_shards
        return result

    def snapshot(self):
        return {
            "kind": "sharded", "capacity": self.capacity, "width": self.width,
            "num_shards": self.num_shards,
            "shards": [ring.snapshot() for ring in self.shards],
        }

    def restore(self, snapshot):
        if (snapshot.get("kind") != "sharded"
                or snapshot.get("num_shards") != self.num_shards
                or snapshot.get("capacity") != self.capacity
                or snapshot.get("width") != self.width):
            raise ValueError("checkpoint sharding does not match configuration")
        if len(snapshot.get("shards", [])) != self.num_shards:
            raise ValueError("invalid checkpoint shard count")
        for ring, saved in zip(self.shards, snapshot["shards"]):
            ring.restore(saved)

    def reset_profile(self):
        for ring in self.shards:
            ring.reset_profile()


class PerActorReplay(ShardedReplay):
    """One independently locked replay partition per actor."""

    def __init__(self, ctx, capacity, width, actors, native=False, producers=1):
        self.actors = int(actors)
        super().__init__(ctx, capacity, width, self.actors, native=native,
                         producers=producers)
