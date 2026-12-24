"""Synthetic IPC/replay benchmark. Measures fixed work, with concurrent sampling."""
import argparse
import csv
import multiprocessing as mp
import os
import queue
import time
import numpy as np
import psutil
from .transport import Transport, Collector, Batcher, MODES

def producer(t, gate, ready, stats, actor, n, workload):
    batcher = Batcher(t, measure=True)
    row = np.full(t.ring.width, float(actor), dtype=np.float64)
    ready.put(actor)
    gate.wait()
    for i in range(n):
        row[0] = time.monotonic()
        row[1] = 0
        row[2] = actor * n + i
        # Payload is synthetic, not CartPole experience.
        batcher.add(row.copy())
        if workload == "bursty" and (i // 128) % 2:
            time.sleep(0.0005)
    batcher.flush()
    stats.put(batcher.delays)

def percentile(values, p):
    return float(np.percentile(values, p)) if len(values) else float("nan")

def run(mode, actors, n, width, capacity=2048, batch=32, workload="steady", seed=0):
    ctx = mp.get_context("spawn")
    t = Transport(ctx, mode, capacity, width, batch, actors=actors)
    gate, ready, stats = ctx.Event(), ctx.Queue(), ctx.Queue()
    collector = Collector(t, measure=True)
    workers = [ctx.Process(target=producer, args=(t, gate, ready, stats, i, n, workload))
               for i in range(actors)]
    for p in workers:
        p.start()
    process = psutil.Process()
    cpu_before = os.times()
    peak_rss = 0
    sample_ms, delays = [], []
    samples = 0
    rng = np.random.default_rng(seed)
    try:
        for _ in workers:
            ready.get(timeout=30)
        collector.start()
        start = time.monotonic()
        gate.set()
        expected = actors * n
        while t.ring.total() < expected:
            if collector.error or any(p.exitcode not in (None, 0) for p in workers):
                raise RuntimeError("worker or collector failed")
            if time.monotonic() - start > 120:
                raise TimeoutError("benchmark stalled")
            if t.ring.size() >= 64:
                before = time.monotonic()
                t.ring.sample(64, rng)
                sample_ms.append((time.monotonic() - before) * 1000)
                samples += 64
            rss = process.memory_info().rss
            for worker in workers:
                if worker.pid and worker.is_alive():
                    try:
                        rss += psutil.Process(worker.pid).memory_info().rss
                    except psutil.Error:
                        pass
            peak_rss = max(peak_rss, rss)
            time.sleep(0.001)
        elapsed = time.monotonic() - start
        for _ in workers:
            delays.extend(stats.get(timeout=30))
        for p in workers:
            p.join(timeout=10)
            if p.exitcode != 0:
                raise RuntimeError("worker did not exit cleanly")
        collector.close()
        cpu_after = os.times()
        cpu_s = ((cpu_after.user + cpu_after.system + cpu_after.children_user
                  + cpu_after.children_system)
                 - (cpu_before.user + cpu_before.system + cpu_before.children_user
                    + cpu_before.children_system))
        delays.extend(collector.delays)
        if len(delays) != expected or t.ring.total() != expected:
            raise RuntimeError("incomplete accounting")
        profile = t.ring.profile()
        wall_ms = elapsed * 1000
        return dict(mode=mode, actors=actors, records_per_actor=n, width=width,
                    payload_bytes=width*8, capacity=capacity, batch=batch, workload=workload,
                    seed=seed, elapsed_s=elapsed, insert_per_s=expected/elapsed,
                    sampled_per_s=samples/elapsed, delivery_p50_ms=percentile(delays,50),
                    delivery_p95_ms=percentile(delays,95), delivery_p99_ms=percentile(delays,99),
                    sample_p50_ms=percentile(sample_ms,50), sample_p99_ms=percentile(sample_ms,99),
                    samples=samples, ring_bytes=capacity*width*8,
                    lock_calls=profile["lock_calls"],
                    lock_wait_ms=profile["lock_wait_ms"],
                    lock_hold_ms=profile["lock_hold_ms"], copy_ms=profile["copy_ms"],
                    wait_wall_ratio=profile["lock_wait_ms"] / wall_ms,
                    cpu_s=cpu_s, cpu_cores_used=cpu_s/elapsed,
                    peak_rss_mb=peak_rss/(1024*1024))
    finally:
        gate.set()
        for p in workers:
            if p.is_alive():
                p.terminate()
            p.join(timeout=2)
        collector.close()
        for q in (ready, stats, t.queue):
            if q is not None:
                q.close()

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    p.add_argument("--actors", nargs="+", type=int, default=[1, 4])
    p.add_argument("--widths", nargs="+", type=int, default=[16, 512])
    p.add_argument("--records", type=int, default=4000)
    p.add_argument("--capacity", type=int, default=2048)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--workload", choices=["steady","bursty"], default="steady")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--out", default="results/benchmark.csv")
    a = p.parse_args()
    if min(a.actors + a.widths + [a.records,a.capacity,a.batch,a.repeats]) <= 0 or min(a.widths)<3:
        p.error("positive sizes required; width >= 3")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    cases = [(m,n,w,r) for r in range(a.repeats) for n in a.actors for w in a.widths for m in a.modes]
    np.random.default_rng(42).shuffle(cases) # Avoid fixed order bias.
    with open(a.out,"w",newline="") as f:
        writer = None
        for m,n,w,r in cases:
            result = run(m,n,a.records,w,a.capacity,a.batch,a.workload,r)
            if writer is None:
                writer=csv.DictWriter(f,fieldnames=list(result),lineterminator="\n")
                writer.writeheader()
            writer.writerow(result)
            f.flush()
            print(m,n,w,r,round(result["insert_per_s"]),round(result["delivery_p99_ms"],2),flush=True)

if __name__ == "__main__":
    main()
