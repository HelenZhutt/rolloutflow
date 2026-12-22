# Initial experimental report

## Setup

Single Linux x86-64 execution environment, 9 visible logical CPUs, about 9.7 GiB RAM, CPU-only PyTorch. Python 3.12.16, NumPy 2.3.5, Gymnasium 1.4.0, PyTorch 2.16.0+cpu, pybind11 3.1.0, GCC 14.2.0. BLAS and OpenMP thread counts set to 1. This is a shared/cloud execution environment, not guaranteed dedicated hardware.

### Synthetic steady workload

4 transports × 3 actor counts × 2 record sizes × 3 repeats = 72 runs. Each actor generates exactly 10,000 records. Ring capacity 2,048; maximum batch 32; age-triggered flush at 5 ms on arrival; sampling request size 64 with a 1 ms sleep between sampling calls. Case order randomized. Warm-up/startup of actors not counted. See `results/steady.csv` and `results/steady_summary.csv`.

Selected configuration: 4 actors, 4,096-byte synthetic records.

| Transport | Median records/s | Median delivery P99 (ms) |
|---|---:|---:|
| queue | 17,095 | 24.76 |
| batched | 128,796 | 65.59 |
| shared | 487,429 | 0.87 |
| native | 573,203 | 0.76 |

In this configuration the native path is approximately 33.5× the single-record queue baseline and 1.18× the NumPy shared-memory path. These ratios are from medians of three trials, not guarantees. Native throughput varied from ~281k to ~818k records/s, and the shared-memory results overlap this range. Most of the improvement appears associated with batching and direct shared-memory transport, not C++ alone. Batching improved throughput here but increased delivery tail latency, consistent with queue accumulation. The high variance prevents a strong claim of a native advantage.

Native throughput for 128-byte records fell from ~1.13M records/s at four actors to ~747k at eight actors. This shows sublinear scaling and possible contention or scheduling overhead; it does not prove lock contention is the cause. Profiling is still required.

### Bursty workload

2 queue transports × 2 actor counts × 3 repeats = 12 runs; 2,000 synthetic records per actor, 128 bytes each. Every other 128-record block is paced with 0.5 ms sleep per record. See `results/bursty.csv` and `results/bursty_summary.csv`.

| Actors | Fixed throughput | Adaptive throughput | Fixed P99 (ms) | Adaptive P99 (ms) |
|---:|---:|---:|---:|---:|
| 1 | 3,286 | 3,125 | 6.26 | 7.35 |
| 4 | 13,452 | 13,157 | 5.73 | 5.65 |

No consistent benefit from the current rate-based heuristic. A better rate estimator and deadline-aware flushing could be investigated, but the present result should not be described as an improvement.

### Correctness

10 tests passed: empty sampling, circular wraparound, oversized inserts, non-destructive sampling, concurrent writes/read snapshots for Python and C++, and all five transport paths. They verify basic invariants, not comprehensive concurrency safety or failure recovery.

### Reproduction

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python build_native.py
python -m pytest -q
python -m rolloutflow.benchmark --modes queue batched shared native --actors 1 4 8 --widths 16 512 --records 10000 --repeats 3 --out results/steady.csv
python -m rolloutflow.summarize results/steady.csv --out results/steady_summary.csv
python -m rolloutflow.benchmark --modes batched adaptive --actors 1 4 --widths 16 --records 2000 --repeats 3 --workload bursty --out results/bursty.csv
python -m rolloutflow.summarize results/bursty.csv --out results/bursty_summary.csv
```

The exploratory `pilot_steady.csv` was collected during initial testing, partly overlapping an initial training smoke run, and is excluded from the above conclusions.
