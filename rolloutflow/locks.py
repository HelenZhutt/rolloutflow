"""Process-shared primitives that survive the death of a participant.

``multiprocessing.Lock`` is not robust: if its holder is SIGKILLed, everybody
else waits forever. ``OwnedLock`` records the holder's pid so that a supervisor
which has *already observed* the holder's exit can repair the protected data
and release the lock on its behalf. Normal acquire/release stays a plain
semaphore operation plus one shared store.
"""
import ctypes
import os
import time


class OwnedLock:
    def __init__(self, ctx):
        self._lock = ctx.Lock()
        self._owner = ctx.RawValue(ctypes.c_longlong, 0)

    def acquire(self):
        self._lock.acquire()
        self._owner.value = os.getpid()

    def release(self):
        self._owner.value = 0
        self._lock.release()

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *exc):
        self.release()

    def recover(self, dead_pid, repair=None, settle_s=0.5):
        """Release the lock if *dead_pid* died holding it; return True if so.

        Call only after the process has been reaped. A holder can also die in
        the few instructions where the semaphore is taken but the pid is not
        recorded. That state is indistinguishable from a live holder caught in
        the same window, so it is treated as abandoned only when it persists
        for every probe during ``settle_s``.
        """
        deadline = time.monotonic() + settle_s
        while self._owner.value != dead_pid:
            if self._owner.value != 0:
                return False  # Somebody else acquired it after the dead process.
            if self._lock.acquire(block=False):
                self._lock.release()
                return False
            if time.monotonic() > deadline:
                break
            time.sleep(0.001)
        try:
            if repair is not None:
                repair()
        finally:
            self.release()
        return True


class StopFlag:
    """Lock-free one-way flag.

    ``multiprocessing.Event.is_set`` takes an internal lock, so an Actor killed
    inside it would block every other process. A single aligned byte does not.
    """

    def __init__(self, ctx):
        self._flag = ctx.RawValue(ctypes.c_byte, 0)

    def set(self):
        self._flag.value = 1

    def is_set(self):
        return bool(self._flag.value)
