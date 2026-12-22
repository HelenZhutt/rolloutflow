"""Fixed-capacity, process-shared replay; one lock protects metadata and rows."""
import ctypes
import time
import numpy as np

class ReplayRing:
    def __init__(self, ctx, capacity, width, native=False):
        if capacity <= 0 or width < 3:
            raise ValueError("positive capacity and width >= 3 required")
        self.capacity = capacity
        self.width = width
        self.native = native
        if native:
            from . import _native  # Fail immediately if extension not built.
        # RawArray is explicitly shared between multiprocessing workers.
        self.storage = ctx.RawArray(ctypes.c_double, capacity * width)
        self.count = ctx.RawValue(ctypes.c_longlong, 0)
        self.lock = ctx.Lock()

    def view(self):
        return np.frombuffer(self.storage, dtype=np.float64).reshape(self.capacity, self.width)

    def total(self):
        with self.lock:
            return self.count.value

    def size(self):
        return min(self.total(), self.capacity)

    def insert(self, rows):
        rows = np.array(rows, dtype=np.float64, order="C", copy=True)
        if rows.ndim != 2 or rows.shape[1] != self.width or len(rows) == 0:
            raise ValueError("expected nonempty 2D batch of matching width")
        n = len(rows)
        with self.lock:
            # Timestamp when write lock is acquired; delivery latency excludes final copy.
            rows[:, 1] = time.monotonic()
            delays = (rows[:, 1] - rows[:, 0]) * 1000
            keep = rows[-self.capacity:]
            start = (self.count.value + n - len(keep)) % self.capacity
            data = self.view()
            if self.native:
                from . import _native
                _native.write_rows(data, keep, start)
            else:
                first = min(len(keep), self.capacity - start)
                data[start:start + first] = keep[:first]
                data[:len(keep) - first] = keep[first:]
            self.count.value += n
        return delays

    def sample(self, batch_size, rng):
        if batch_size <= 0:
            raise ValueError("positive batch size required")
        with self.lock:
            size = min(self.count.value, self.capacity)
            if size == 0:
                raise ValueError("cannot sample empty buffer")
            ids = rng.integers(0, size, size=batch_size, dtype=np.int64)
            data = self.view()
            if self.native:
                from . import _native
                return _native.sample_rows(data, ids)
            return data[ids]  # NumPy advanced indexing already returns an independent copy.
