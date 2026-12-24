# RolloutFlow Technical Report

> **Archived.** Superseded by [TECHNICAL_REPORT.md](../../TECHNICAL_REPORT.md).
> Three measurement problems were found in v0.6 and affect numbers below:
> contention timings include part of the worker start-up; sample age was read after
> evaluation and from the last batch only; and the asynchronous comparison ran
> with Actors on the critical path, so it could not reveal learner-side gains.
> The "restart latency" is the duration of `Process.start()`, not recovery time.

## Research question

How can replay storage, synchronization and flow control improve a single-host asynchronous RL pipeline without changing its data distribution or training budget?

## Reproducibility

Report generated on `macOS-15.7.3-arm64-arm-64bit` with Python `3.12.4`. Raw CSV files are retained under `results/`; medians below are descriptive, not confidence intervals.

## Fixed-work lock contention

| Architecture | Actors | Median records/s | Median wait/wall |
|---|---:|---:|---:|
| global | 4 | 374,098 | 0.648 |
| global | 8 | 484,245 | 2.879 |
| sharded | 4 | 388,602 | 0.222 |
| sharded | 8 | 511,650 | 0.275 |

Wait/wall is cumulative across processes and can exceed 1. A replay microbenchmark speedup is not an end-to-end training speedup.

![Contention results](../../results/contention_v04.png)

## Fixed-data NumPy DQN control

| Architecture | Median updates/s | Median reward | Median final loss |
|---|---:|---:|---:|
| global | 14,636 | 9.4 | 1.123 |
| sharded | 7,896 | 9.4 | 0.922 |

This experiment fixes transitions and optimizer updates. It checks the control path; it does not establish convergence.

## Native C++ sharded sampler

Fixed-data benchmark with 8 shards and 64-double rows. It isolates sampling overhead and has no concurrent writers.

| Batch | Python rows/s | C++ plan + gather rows/s | Speedup |
|---:|---:|---:|---:|
| 32 | 418,971 | 776,519 | 1.85× |
| 64 | 659,512 | 1,473,003 | 2.23× |
| 256 | 1,260,275 | 4,992,536 | 3.96× |
| 1024 | 1,524,406 | 12,159,793 | 7.98× |

![Native sampling throughput](../../results/native_sampling.png)

## Fixed-budget asynchronous training

All groups use 10,000 environment steps and 1,000 learner updates. Values are medians across three seeds.

| Mode | Flow | Elapsed s | Reward | Replay sample ms | Sample age ms |
|---|---|---:|---:|---:|---:|
| native_sharded | adaptive | 0.997 | 108.6 | 36.3 | 625.9 |
| native_sharded | none | 0.988 | 193.2 | 35.9 | 598.1 |
| sharded | adaptive | 0.999 | 124.8 | 81.6 | 582.7 |
| sharded | none | 0.958 | 103.4 | 81.2 | 546.4 |
| shared | adaptive | 0.989 | 177.0 | 13.1 | 618.8 |
| shared | none | 0.968 | 131.2 | 13.1 | 584.1 |

![Asynchronous trade-offs](../../results/async_tradeoffs.png)

## Actor failure injection

All 3 runs detected and restarted one Actor while still committing the exact 10,000-row budget. Median process restart call latency was 3.52 ms and median total elapsed time was 0.899 s. Injection occurs at a lock-free safe point because Python multiprocessing mutexes are not robust to arbitrary SIGKILL.

![Recovery and device validation](../../results/reliability_devices.png)

## Freshness-aware sampling

With a configured maximum policy lag of 200, median observed P95 lag fell to 400 and median sample age to 185.0 ms. Only 57.8% of the final candidate batch met the threshold, so the bounded fallback filled the rest. Sampling cost rose to 223.5 ms and median reward was 223.8; freshness is therefore a measured trade-off, not a universal improvement.

![Freshness trade-off](../../results/freshness_tradeoff.png)

## Device-path smoke test

| Device | Elapsed s | Reward |
|---|---:|---:|
| CPU | 0.472 | 9.0 |
| MPS | 0.869 | 9.4 |

MPS executed successfully but was slower for this tiny network; device support is not evidence of useful accelerator utilization.

## Correctness and claims boundary

Tests cover circular overwrite, concurrent snapshots, occupancy-aware sampling, native kernels, checkpoint round-trips, freshness sampling and adaptive pacing. Checkpoints are atomic local files and must be trusted before loading. The project does not claim multi-node scaling, exactly-once delivery, lock-free replay or production fault tolerance.

## Reproduce

Run `bash run_experiments.sh`, then regenerate this document with `python -m rolloutflow.report --out TECHNICAL_REPORT.md`.
