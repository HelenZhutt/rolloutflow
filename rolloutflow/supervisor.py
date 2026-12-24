"""Actor supervision: failure detection, lock repair, budget refund, restart."""
import os
import signal
import threading
import time
from multiprocessing import connection


class Supervisor(threading.Thread):
    """Waits on process sentinels, so detection does not depend on learner speed.

    It must be a separate thread: a learner blocked on a lock abandoned by a
    dead Actor could never reach code that repairs that lock.
    """

    def __init__(self, spawn, workers, transport, shared_locks, reserved, budget_lock,
                 env_budget, max_restarts, fault_requests, fault_times, trace=False,
                 spawn_standby=None, standbys=0):
        super().__init__(daemon=True)
        self.spawn, self.workers, self.transport = spawn, workers, transport
        self.shared_locks, self.budget_lock = shared_locks, budget_lock
        self.reserved, self.env_budget = reserved, env_budget
        self.max_restarts = max_restarts
        self.fault_requests, self.fault_times = fault_requests, fault_times
        # Idle, fully imported processes: (process, pipe used to assign an Actor).
        self.spawn_standby = spawn_standby
        self.standby = [spawn_standby() for _ in range(standbys)]
        self.error = None
        self.events = []
        self.trace = [] if trace else None
        self._stopping = threading.Event()

    @property
    def restarts(self):
        return sum(event["restarted"] for event in self.events)

    def run(self):
        try:
            while not self._stopping.is_set():
                running = {p.sentinel: a for a, p in self.workers.items()
                           if p is not None}
                awaiting = [e for e in self.events
                            if e["restarted"] and e["first_insert_s"] is None]
                timeout = 0.001 if awaiting else 0.01 if self.trace is not None else 0.05
                ready = connection.wait(list(running), timeout) if running else []
                if not running:
                    time.sleep(timeout)
                now = time.monotonic()
                if self.trace is not None:
                    self.trace.append((now, self._committed()))
                for event in awaiting:
                    if self.transport.ring.committed_by(event["actor"]) > event["baseline"]:
                        event["first_insert_s"] = now - event["fault_time"]
                for sentinel in ready:
                    if self._stopping.is_set():
                        break
                    self._handle_exit(running[sentinel], now)
        except BaseException as exc:
            self.error = exc

    def _committed(self):
        # Aligned 64-bit reads; an approximate progress trace needs no lock.
        ring = self.transport.ring
        return sum(r.count.value for r in getattr(ring, "shards", [ring]))

    def _handle_exit(self, actor, detected):
        process = self.workers[actor]
        process.join()
        if process.exitcode == 0:
            self.workers[actor] = None
            return
        fault_time = self.fault_times[actor] or detected
        locks = [lock.recover(process.pid) for lock in self.shared_locks]
        ring_repaired = self.transport.ring.recover(process.pid, actor)
        if self.transport.queue is not None:
            self._settle_queue(actor)
        baseline = self.transport.ring.committed_by(actor)
        with self.budget_lock:
            # Steps that were reserved but never reached replay are refunded, so
            # a fixed production budget still drains exactly.
            lost = self.reserved[actor] - baseline
            self.reserved[actor] = baseline
            exhausted = bool(self.env_budget
                             and sum(self.reserved) >= self.env_budget)
        event = {"actor": actor, "exitcode": process.exitcode,
                 "fault_time": fault_time,
                 "detection_ms": (detected - fault_time) * 1000,
                 "repair_ms": (time.monotonic() - detected) * 1000,
                 "abandoned_locks": sum(locks) + int(ring_repaired),
                 "lost_transitions": int(lost), "baseline": baseline,
                 "restarted": False, "takeover": "", "restart_call_ms": 0.0, "first_insert_s": None}
        self.events.append(event)
        self.fault_requests[actor] = 0
        self.fault_times[actor] = 0.0
        if exhausted:
            self.workers[actor] = None
            return
        if self.restarts >= self.max_restarts:
            raise RuntimeError(f"actor {actor} exited with {process.exitcode}; "
                               "restart budget exhausted")
        before = time.monotonic()
        incarnation = sum(e["actor"] == actor for e in self.events)
        process = self._activate_standby(actor, incarnation)
        event["takeover"] = "standby" if process else "cold"
        self.workers[actor] = process or self.spawn(actor, incarnation)
        event["restart_call_ms"] = (time.monotonic() - before) * 1000
        event["restarted"] = True
        if process:
            self.standby.append(self.spawn_standby())

    def _activate_standby(self, actor, incarnation):
        while self.standby:
            process, pipe = self.standby.pop(0)
            try:
                if process.exitcode is None:
                    pipe.send((actor, incarnation))
                    return process
            except BrokenPipeError:
                process.join()
            finally:
                pipe.close()
        return None

    def _settle_queue(self, actor, quiet_s=0.1):
        """Best effort: let the collector drain rows the dead Actor had sent."""
        last, since = self.transport.ring.committed_by(actor), time.monotonic()
        while time.monotonic() - since < quiet_s:
            time.sleep(0.01)
            current = self.transport.ring.committed_by(actor)
            if current != last:
                last, since = current, time.monotonic()

    def kill(self, actor):
        """Inject SIGKILL at an arbitrary instruction; False if not running."""
        process = self.workers.get(actor)
        if process is None:
            return False
        # Do not poll exitcode here: only the supervisor thread may reap.
        self.fault_times[actor] = time.monotonic()
        try:
            os.kill(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            return False
        return True

    def close(self):
        self._stopping.set()
        if self.ident is not None:
            self.join(timeout=10)
