# RolloutFlow — Initial results

> **Archived.** Superseded by [TECHNICAL_REPORT.md](../../TECHNICAL_REPORT.md).
> Three measurement problems were found in v0.6 and affect numbers below:
> contention timings include part of the worker start-up; sample age was read after
> evaluation and from the last batch only; and the asynchronous comparison ran
> with Actors on the critical path, so it could not reveal learner-side gains.
> The "restart latency" is the duration of `Process.start()`, not recovery time.

## Setup

Single Linux x86-64 cloud environment, 9 visible logical CPUs, about 9.7 GiB RAM, CPU-only PyTorch. Python 3.12.16, NumPy 2.3.5, Gymnasium 1.4.0, PyTorch 2.16.0+cpu, pybind11 3.1.0, GCC 14.2.0. OpenBLAS/OMP thread counts = 1. Dedicated hardware is not guaranteed.

## Synthetic steady workload

72 runs: four transports, three actor counts (1/4/8), two record sizes (128/4096 bytes), three repetitions. Each actor produces 5,000 records; 2,048-slot replay, maximum batch 32, arrival-triggered 5 ms flush, 64-sample reads with 1 ms sleep. Cases randomized. Ranges are min–max, not confidence intervals.

Selected configuration: four actors, 4,096-byte records.

| Mode | Median committed records/s | Min–max records/s | Median delivery P99 (ms) |
|---|---:|---:|---:|
| queue | 19,254 | 18,145–21,981 | 24.15 |
| batched | 112,626 | 112,070–140,177 | 59.89 |
| shared | 383,818 | 376,647–473,762 | 1.90 |
| native | 353,673 | 346,976–480,741 | 1.49 |

Native/queue throughput ratio: 18.37×; native/NumPy shared-memory ratio: 0.92×. These ratios are configuration-specific medians, not production claims. Direct-memory transport removes queue serialization; the native comparison isolates the copy implementation better than comparing native directly against queue. Ranges may overlap. End-to-end training can behave differently.

### Scaling

| Mode | Payload (bytes) | 1 actor | 4 actors | 8 actors |
|---|---:|---:|---:|---:|
| queue | 128 | 34,226 | 25,612 | 23,286 |
| queue | 4096 | 25,413 | 19,254 | 20,687 |
| batched | 128 | 259,315 | 559,453 | 446,716 |
| batched | 4096 | 165,524 | 112,626 | 100,964 |
| shared | 128 | 532,939 | 1,290,312 | 1,116,944 |
| shared | 4096 | 301,597 | 383,818 | 332,169 |
| native | 128 | 453,300 | 963,139 | 761,437 |
| native | 4096 | 270,273 | 353,673 | 305,072 |

Scaling can be sublinear or nonmonotonic. The experiment does not isolate mutex wait, CPU scheduling or memory-bandwidth effects. Profiling is needed to assign causes.

## Bursty workload

12 runs: fixed vs adaptive queue, 1/4 actors, 128-byte records, three repetitions, 2,000 records per actor. Every other 128-record block is paced by 0.5 ms sleeps.

| Actors | Fixed records/s | Adaptive records/s | Fixed P99 ms | Adaptive P99 ms |
|---:|---:|---:|---:|---:|
| 1 | 3,389 | 3,353 | 5.79 | 5.71 |
| 4 | 12,814 | 12,972 | 7.84 | 5.60 |

The adaptive policy is a simple heuristic. Evaluate throughput and delivery latency jointly; results at a single workload do not establish superiority. The latency check occurs at arrivals, not a hard deadline.

## Actual CartPole training

Two actors, 3,000 learner updates, seeds 0/1/2 per path, 64 samples per update. Greedy evaluation on five seeded held-out episodes every 250 learner updates. Time includes startup and evaluation. All timings are CPU-only.

| Path | Seed | Final mean reward | Elapsed s | Inserted transitions | First observed mean reward ≥ 400 (s) |
|---|---:|---:|---:|---:|---:|
| queue | 0 | 153.6 | 6.22 | 29881 | not reached |
| queue | 1 | 168.6 | 6.16 | 30535 | not reached |
| queue | 2 | 218.2 | 6.77 | 31535 | not reached |
| native | 0 | 149.0 | 3.59 | 18520 | not reached |
| native | 1 | 226.8 | 3.45 | 18078 | not reached |
| native | 2 | 160.4 | 4.15 | 20333 | not reached |

The runs show a working RL training pipeline and variation in learning. Different collection rates change replay ratios and sample ages. This pilot does not establish a causal improvement in time-to-target reward. Target achievement is assessed only at evaluation checkpoints; non-achievement is not discarded. A controlled replay-ratio experiment is the next step.

## Contention-aware replay (v0.3)

The repository now includes a fixed-work comparison of a single global replay lock and actor-routed sharded locks. Each operation records mutex wait time, mutex hold time and row-copy time. The current `results/contention.csv` was generated on an Apple Silicon macOS host with 20,000 4 KiB rows per actor, 500 learner sample calls and five repetitions per case.

| Architecture | Actors | Median records/s | Median cumulative wait / wall time |
|---|---:|---:|---:|
| Global lock | 4 | 374,098 | 0.648 |
| Sharded locks | 4 | 388,602 | 0.222 |
| Global lock | 8 | 484,245 | 2.879 |
| Sharded locks | 8 | 511,650 | 0.275 |

Sharding greatly reduced measured lock waiting and was 3.9% faster at four actors and 5.7% faster at eight on this host. The smaller throughput gain relative to the wait-time reduction is evidence that mutex waiting is only one component of elapsed time and that process scheduling, memory bandwidth and extra per-shard bookkeeping matter. Cumulative wait/wall can exceed 1 because several processes can wait simultaneously.

The sharded learner uses occupancy-aware sampling. If shards contain 600, 300 and 100 rows, they receive approximately 60%, 30% and 10% of sample selections. This preserves global row-level uniformity; selecting the three shards with equal probability would bias the result toward the smallest shard.

`python -m rolloutflow.controlled` supplies global and sharded replay with the same 5,000 pre-generated CartPole transitions and performs 500 NumPy DQN updates for each of three seeds. Median evaluation reward was 9.4 in both groups. Global sampling reached 14,701 updates/s versus 7,647 for sharded sampling because the learner touches multiple locks and arrays per batch. This control exposes the expected read-side cost; it is not a replacement for the asynchronous PyTorch experiment and the short random-policy dataset is not sufficient to solve CartPole.

## Native sharded sampling (v0.5)

The fixed-data microbenchmark compares the original Python sharded sampler with the two-stage C++17 sampler at identical capacity (8,192 rows), width (64 doubles), shard count (8), iteration count and seeds. C++ constructs a grouped selection plan, then gathers each shard directly into final output positions. It excludes concurrent producers and therefore isolates learner-side sampling overhead.

| Batch | Python rows/s | C++ plan + gather rows/s | Speedup |
|---:|---:|---:|---:|
| 32 | 418,971 | 776,519 | 1.85× |
| 64 | 659,512 | 1,473,003 | 2.23× |
| 256 | 1,260,275 | 4,992,536 | 3.96× |
| 1,024 | 1,524,406 | 12,159,793 | 7.98× |

The gain grows with batch size because native planning replaces Python multinomial allocation, concatenation and shuffle. The implementation deliberately locks one shard at a time rather than taking a global read barrier. In a concurrent producer/sample smoke matrix, native-to-Python insertion throughput ranged from 0.78× to 1.05× across four configurations, so the learner-side gain is not an end-to-end throughput claim.

## Fault-tolerant and controlled training (v0.4)

The strict asynchronous matrix fixes 10,000 generated transitions and 1,000 learner updates for every architecture/flow-control pair across three seeds. All groups therefore have Replay Ratio 6.4. After the v0.5 native change, median elapsed time was approximately 0.95–1.01 seconds on this host; reward varied substantially by seed, so these short runs do not establish a learning-quality winner. Python sharding consumed about 81–82 ms cumulatively, while native sharding required about 36 ms and the global shared ring about 13 ms. Thus the native path removed more than half of Python sharding overhead without creating a measurable total-runtime win in this small workload.

Three fault-injection runs each restarted one Actor and still committed exactly 10,000 transitions. Median process restart-call latency was 3.52 ms. A separate save/resume smoke test restored the model, target, optimizer, RNG, counters and Replay data and continued from learner step 30 to 40. Failure injection occurs between lock operations; arbitrary SIGKILL can abandon Python's non-robust multiprocessing mutex.

The CPU and Apple MPS paths both executed successfully. For the 200-update smoke test, CPU took 0.472 s and MPS took 0.869 s; the tiny DQN does not use enough computation to benefit from accelerator overhead.

Freshness-aware sampling with a configured maximum lag of 200 reduced median observed P95 policy lag from 1,000 to 400 and median sample age from about 583 ms to 185 ms. It increased cumulative sampling cost from about 82 ms to 224 ms. Reward is highly variable in these short runs, so this is evidence for a freshness-versus-overhead trade-off, not evidence that filtering improves or harms learning quality.

30 tests cover circular overwrite, oversized insert, empty sampling, sample independence, concurrent global and native-sharded writes, all eight transport modes, uneven-shard sampling distribution on both implementations, native plan layout, bounds validation, seeded determinism and lock cleanup, per-actor routing, profiling, replay snapshot restore, atomic checkpoints, adaptive pacing, freshness filtering and NumPy learner updates. Remaining research extensions are true multi-host transport, robust inter-process mutex recovery and longer statistical trials. No multi-node, lock-free, exactly-once or production fault-tolerance claims are made.

Raw and aggregate CSVs plus charts are under results/. Archival initial data are excluded from this report. See run_experiments.sh for reproduction commands.
