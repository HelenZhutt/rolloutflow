"""Fixed-data microbenchmark for Python and fused C++ sharded sampling."""
import argparse
import csv
import multiprocessing as mp
import os
import time

import numpy as np

from .replay import ShardedReplay


def run(native, capacity, width, shards, batch, iterations, seed):
    replay = ShardedReplay(
        mp.get_context("spawn"), capacity, width, shards, native=native
    )
    base, extra = divmod(capacity, shards)
    for shard in range(shards):
        count = base + (shard < extra)
        rows = np.empty((count, width), dtype=np.float64)
        rows[:, 0] = time.monotonic()
        rows[:, 1:] = shard
        replay.insert(rows, shard=shard)

    rng = np.random.default_rng(seed)
    for _ in range(10):
        replay.sample(batch, rng)
    replay.reset_profile()
    started = time.perf_counter()
    checksum = 0.0
    for _ in range(iterations):
        checksum += float(replay.sample(batch, rng)[0, -1])
    elapsed = time.perf_counter() - started
    profile = replay.profile()
    samples = batch * iterations
    return {
        "implementation": "cpp_fused" if native else "python",
        "capacity": capacity,
        "width": width,
        "shards": shards,
        "batch": batch,
        "iterations": iterations,
        "seed": seed,
        "elapsed_s": elapsed,
        "samples_per_s": samples / elapsed,
        "calls_per_s": iterations / elapsed,
        "lock_wait_ms": profile["lock_wait_ms"],
        "lock_hold_ms": profile["lock_hold_ms"],
        "copy_ms": profile["copy_ms"],
        "checksum": checksum,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--capacity", type=int, default=16384)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--shards", type=int, default=8)
    parser.add_argument("--batches", nargs="+", type=int, default=[32, 64, 256, 1024])
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--out", default="results/native_sampling.csv")
    args = parser.parse_args()
    if (min(args.capacity, args.width, args.shards, args.iterations, args.repeats,
            *args.batches) <= 0 or args.shards > args.capacity or args.width < 3):
        parser.error("positive sizes, width >= 3, and shards <= capacity required")

    cases = [(native, batch, seed) for seed in range(args.repeats)
             for batch in args.batches for native in (False, True)]
    np.random.default_rng(2027).shuffle(cases)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as handle:
        writer = None
        for native, batch, seed in cases:
            result = run(native, args.capacity, args.width, args.shards,
                         batch, args.iterations, seed)
            if writer is None:
                writer = csv.DictWriter(handle, fieldnames=result, lineterminator="\n")
                writer.writeheader()
            writer.writerow(result)
            handle.flush()
            print(result["implementation"], batch, seed,
                  round(result["samples_per_s"]), flush=True)


if __name__ == "__main__":
    main()
