"""SIGKILL replay writers at random instants while a reader checks every row.

A training Actor holds a replay lock for well under 1% of its time, so a
handful of kills there almost never abandons one. Here writers do nothing but insert,
which makes the dangerous case common enough to measure.
"""
import argparse
import csv
import multiprocessing as mp
import os
import signal
import threading
import time

import numpy as np

from .replay import ReplayRing, ShardedReplay

WIDTH, CAPACITY, BATCH, WRITERS = 256, 256, 32, 2


def _hammer(replay, producer, value):
    rows = np.empty((BATCH, WIDTH))
    while True:
        rows[:, 2:] = value
        value += 1
        replay.insert(rows, shard=producer, producer=producer)


def run(architecture, rounds, seed):
    ctx = mp.get_context("spawn")
    replay = (ShardedReplay(ctx, CAPACITY, WIDTH, WRITERS, native=True, producers=WRITERS)
              if architecture == "sharded"
              else ReplayRing(ctx, CAPACITY, WIDTH, native=True, producers=WRITERS))
    rng = np.random.default_rng(seed)
    done = threading.Event()
    checked, torn = [0], [0]

    def read():
        reader_rng = np.random.default_rng(seed + 1)
        while not done.is_set():
            if replay.size():
                sample = replay.sample(64, reader_rng)
                torn[0] += int((sample[:, 2:] != sample[:, 2:3]).any(axis=1).sum())
                checked[0] += len(sample)

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    abandoned = mismatches = 0
    for round_id in range(rounds):
        workers = [ctx.Process(target=_hammer, args=(replay, p, 1e6 * round_id + 1))
                   for p in range(WRITERS)]
        start = replay.total()
        for worker in workers:
            worker.start()
        deadline = time.monotonic() + 20
        while replay.total() < start + 2 * BATCH:
            if time.monotonic() > deadline:
                raise RuntimeError("writers made no progress")
            time.sleep(0.002)
        time.sleep(rng.random() * 0.02)
        for producer, worker in enumerate(workers):
            os.kill(worker.pid, signal.SIGKILL)
            worker.join()
            abandoned += replay.recover(worker.pid, producer)
        committed = sum(replay.committed_by(p) for p in range(WRITERS))
        mismatches += committed != replay.total()
    done.set()
    reader.join(10)
    return {"architecture": architecture, "seed": seed, "kills": rounds * WRITERS,
            "abandoned_locks_recovered": int(abandoned), "rows_checked": checked[0],
            "torn_rows": torn[0], "counter_mismatches": int(mismatches),
            "reader_stuck": reader.is_alive()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=50)
    parser.add_argument("--seeds", type=int, default=4)
    parser.add_argument("--out", default="results/v06/kill_stress.csv")
    args = parser.parse_args()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    rows = [run(architecture, args.rounds, seed) for seed in range(args.seeds)
            for architecture in ("global", "sharded")]
    with open(args.out, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(rows)


if __name__ == "__main__":
    main()
