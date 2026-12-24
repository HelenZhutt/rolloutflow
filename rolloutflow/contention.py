"""Fixed-work contention experiment for global and sharded replay locks."""
import argparse
import csv
import multiprocessing as mp
import os
import time

import numpy as np

from .replay import ReplayRing, ShardedReplay


def _writer(ring, ready, gate, finished, actor, records, width, batch):
    rng = np.random.default_rng(actor)
    rows = np.empty((batch, width), dtype=np.float64)
    rows[:, -1] = actor
    ready.release()
    gate.wait()
    for offset in range(0, records, batch):
        n = min(batch, records - offset)
        rows[:n] = rng.standard_normal((n, width))
        rows[:n, 0] = time.monotonic()
        rows[:n, 1] = 0
        rows[:n, -1] = actor
        if isinstance(ring, ShardedReplay):
            ring.insert(rows[:n], shard=actor)
        else:
            ring.insert(rows[:n])
    finished.release()


def run(architecture, actors, records, width, capacity, batch, samples, seed):
    ctx = mp.get_context("spawn")
    if architecture == "global":
        ring = ReplayRing(ctx, capacity, width)
    elif architecture == "sharded":
        ring = ShardedReplay(ctx, capacity, width, actors)
    else:
        raise ValueError("architecture must be global or sharded")
    ready, finished, gate = ctx.Semaphore(0), ctx.Semaphore(0), ctx.Event()
    workers = [ctx.Process(target=_writer,
                           args=(ring, ready, gate, finished, actor, records, width, batch))
               for actor in range(actors)]
    launched = time.monotonic()
    for worker in workers:
        worker.start()
    # Interpreter start-up is not replay work. Up to v0.5 it was inside the timed
    # region, which diluted every architecture's throughput by the same constant.
    for _ in workers:
        if not ready.acquire(timeout=60):
            raise TimeoutError("writer did not start")
    startup = time.monotonic() - launched
    ring.reset_profile()
    start = time.monotonic()
    gate.set()
    rng = np.random.default_rng(seed)
    reads = 0
    remaining = actors
    while remaining:
        if reads < samples and ring.size() >= batch:
            ring.sample(batch, rng)
            reads += 1
        # Poll while sampling; once the read budget is spent, block instead of
        # competing with the writers for a core.
        if finished.acquire(timeout=0 if reads < samples else 1):
            remaining -= 1
        if time.monotonic() - start > 120 or any(w.exitcode for w in workers):
            raise RuntimeError("writer failed or stalled")
    while reads < samples:
        ring.sample(batch, rng)
        reads += 1
    elapsed = time.monotonic() - start
    for worker in workers:
        worker.join()
    profile = ring.profile()
    expected = actors * records
    if ring.total() != expected:
        raise RuntimeError("incomplete writes")
    return {
        "architecture": architecture, "actors": actors,
        "shards": actors if architecture == "sharded" else 1,
        "records_per_actor": records, "payload_bytes": width * 8,
        "capacity": capacity, "batch": batch, "sample_calls": samples,
        "seed": seed, "startup_s": startup, "elapsed_s": elapsed,
        "records_per_s": expected / elapsed,
        **profile,
        "wait_wall_ratio": profile["lock_wait_ms"] / (elapsed * 1000),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--architectures", nargs="+", choices=["global", "sharded"],
                        default=["global", "sharded"])
    parser.add_argument("--actors", nargs="+", type=int, default=[4, 8])
    parser.add_argument("--records", type=int, default=20000)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--capacity", type=int, default=8192)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--samples", type=int, default=500)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--out", default="results/contention.csv")
    args = parser.parse_args()
    if min(args.actors + [args.records, args.width, args.capacity, args.batch,
                          args.samples, args.repeats]) <= 0 or args.width < 3:
        parser.error("all sizes must be positive and width >= 3")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    cases = [(arch, actors, repeat) for repeat in range(args.repeats)
             for actors in args.actors for arch in args.architectures]
    np.random.default_rng(42).shuffle(cases)
    with open(args.out, "w", newline="") as handle:
        writer = None
        for arch, actors, repeat in cases:
            result = run(arch, actors, args.records, args.width, args.capacity,
                         args.batch, args.samples, repeat)
            if writer is None:
                writer = csv.DictWriter(handle, fieldnames=list(result),
                                        lineterminator="\n")
                writer.writeheader()
            writer.writerow(result)
            handle.flush()
            print(arch, actors, repeat, round(result["records_per_s"]),
                  round(result["wait_wall_ratio"], 3), flush=True)


if __name__ == "__main__":
    main()
