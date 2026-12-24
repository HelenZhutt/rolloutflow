"""Separate data transport from replay storage, keeping comparisons controlled."""
import queue
import time
import threading
import numpy as np
from .replay import ReplayRing, ShardedReplay, PerActorReplay

MODES = ("queue", "batched", "shared", "native", "adaptive", "sharded",
         "native_sharded", "per_actor")

class Transport:
    def __init__(self, ctx, mode, capacity, width, batch=32, max_wait_ms=5.0,
                 actors=1, shards=None):
        if mode not in MODES or batch < 1 or max_wait_ms <= 0:
            raise ValueError("invalid transport configuration")
        self.mode = mode
        if mode in ("sharded", "native_sharded"):
            self.ring = ShardedReplay(ctx, capacity, width, shards or actors,
                                      native=(mode == "native_sharded"),
                                      producers=actors)
        elif mode == "per_actor":
            self.ring = PerActorReplay(ctx, capacity, width, actors, producers=actors)
        else:
            self.ring = ReplayRing(ctx, capacity, width, native=(mode == "native"),
                                   producers=actors)
        self.queue = ctx.Queue(maxsize=128) if mode in ("queue", "batched", "adaptive") else None
        self.batch = 1 if mode == "queue" else batch
        self.max_wait = max_wait_ms / 1000

    def send(self, rows, stop=None):
        if self.queue is None:
            if self.mode in ("sharded", "native_sharded", "per_actor"):
                # Every producer batch belongs to one actor. Actor id is the last
                # field in both synthetic and CartPole records.
                return self.ring.insert(rows, shard=int(rows[0, -1]),
                                        producer=int(rows[0, -1]))
            return self.ring.insert(rows, producer=int(rows[0, -1]))
        while stop is None or not stop.is_set():
            try:
                self.queue.put(rows, timeout=0.1)
                return None
            except queue.Full:
                pass
        return None

class Collector:
    """Queue modes use one collector thread in the learner process."""
    def __init__(self, transport, measure=False):
        self.transport = transport
        self.delays = []
        self.done = threading.Event()
        self.error = None
        self.measure = measure
        self.thread = None

    def start(self):
        if self.transport.queue is not None:
            self.thread = threading.Thread(target=self.run, daemon=True)
            self.thread.start()

    def run(self):
        try:
            while not self.done.is_set():
                try:
                    rows = self.transport.queue.get(timeout=0.05)
                except queue.Empty:
                    continue
                delays = self.transport.ring.insert(rows, producer=int(rows[0, -1]))
                if self.measure:
                    self.delays.extend(delays.tolist())
        except BaseException as exc:
            self.error = exc

    def close(self):
        self.done.set()
        if self.thread:
            self.thread.join(timeout=5)
            if self.thread.is_alive():
                raise RuntimeError("collector did not stop")
        if self.error:
            raise RuntimeError("collector failed") from self.error

class Batcher:
    """Fixed batching or rate-aware batching, with best-effort age-triggered flush."""
    def __init__(self, transport, stop=None, measure=False):
        self.transport = transport
        self.stop = stop
        self.pending = []
        self.delays = []
        self.measure = measure
        self.last = None
        self.rate = None
        self.flush_ns = 0

    def add(self, row):
        now = time.monotonic()
        if self.last is not None:
            instantaneous = 1 / max(now - self.last, 1e-6)
            self.rate = instantaneous if self.rate is None else 0.9 * self.rate + 0.1 * instantaneous
        self.last = now
        self.pending.append(row)
        target = self.transport.batch
        if self.transport.mode == "adaptive":
            # Aim to fill a batch in half the delay budget; clamp to bounded batch size.
            target = max(1, min(target, int((self.rate or 0) * self.transport.max_wait / 2)))
        if len(self.pending) >= target or now - self.pending[0][0] >= self.transport.max_wait:
            self.flush()

    def flush(self):
        if self.pending:
            before = time.perf_counter_ns()
            rows = np.asarray(self.pending, dtype=np.float64)
            delays = self.transport.send(rows, self.stop)
            if self.measure and delays is not None:
                self.delays.extend(delays.tolist())
            self.pending.clear()
            self.flush_ns += time.perf_counter_ns() - before
