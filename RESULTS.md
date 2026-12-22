# RolloutFlow — Initial results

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

## Correctness and next steps

10 tests passed: circular overwrite, oversized insert, empty sampling, sample independence, concurrent writes/read snapshots and all five transport modes. Next: CPU/lock/total RSS profiling, longer runs with confidence intervals, and controlled replay ratio. No GPU utilization, multi-node scaling, lock-free access or fault recovery claims.

Raw and aggregate CSVs plus charts are under results/. Archival initial data are excluded from this report. See run_experiments.sh for reproduction commands.
