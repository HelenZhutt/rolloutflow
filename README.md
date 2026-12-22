# RolloutFlow

A systems-oriented prototype for studying experience replay and data movement in asynchronous reinforcement learning. The goal is **not** to introduce a new RL algorithm; it is to examine the trade-offs of replay transport, batching, and native data-copy kernels.

## Architecture

```mermaid
flowchart TD
  A[Actor processes: CartPole + epsilon-greedy inference] --> B[Transport: queue / batched / adaptive / direct shared memory]
  B --> C[Process-shared fixed-size replay ring]
  C --> D[PyTorch DQN learner]
  D --> E[Shared model parameter snapshot]
  E --> A
```

- Actors produce transitions `(s, a, r, s', terminated, policy_version, actor_id)`. Time-limit truncation is handled separately from termination.
- Replay samples are selected with replacement; reading does not remove an experience.
- A `multiprocessing.RawArray` supplies shared storage. One process-safe mutex protects row writes, sampling snapshots, and the committed count. This design prioritizes correctness; it is **not lock-free**.
- The native module uses C++17 and pybind11 for ring-copy and gather kernels. It operates on the same shared array and uses the same Python-owned lock. It does not eliminate all copies or replace IPC synchronization.
- Queue modes use a collector thread to write to exactly the same Python-backed ring. Native and shared modes write directly; all use the same uniform sampling policy.
- The adaptive queue estimates the actor's local arrival rate and adjusts target batch size to approximately half a 5 ms age budget, clamped to the fixed maximum. The age check is best effort at arrivals; no timer or strict latency guarantee. A blocked queue can exceed the budget.

## Build and run

Linux and macOS, Python 3.10+ with a C++17 compiler.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python build_native.py
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q
python -m rolloutflow.train --mode native --steps 3000 --out results/train_native.csv
python -m rolloutflow.benchmark --modes queue batched shared native --actors 1 4 8 --widths 16 512 --records 5000 --repeats 3 --out results/steady.csv
python -m rolloutflow.benchmark --modes batched adaptive --actors 1 4 --widths 16 --records 2000 --repeats 3 --workload bursty --out results/bursty.csv
python -m rolloutflow.summarize results/steady.csv --out results/steady_summary.csv
python -m rolloutflow.summarize results/bursty.csv --out results/bursty_summary.csv
```

For CPU-only PyTorch, an alternative install is `pip install torch --index-url https://download.pytorch.org/whl/cpu` before installing other dependencies. No accelerator is required.

## Experiment design

| Mode | Data movement | Replay copy |
|---|---|---|
| queue | one transition per queued message | NumPy |
| batched | batch of up to 32 rows per message, age-triggered flush | NumPy |
| shared | direct shared array, batched | NumPy |
| native | direct shared array, batched | C++ |
| adaptive | rate-dependent queued batch | NumPy |

The synthetic benchmark generates fixed-width records (128 and 4096 bytes including metadata), not real RL transitions. It excludes worker startup, measures fixed total committed records, randomizes case order and performs concurrent 64-row sampling with a 1 ms sleep between calls. The observed sample rate is **not maximum sampling throughput**. Delivery latency is generation-to-write-lock-acquisition, excluding final copy; sample latency measures the entire locked sampling call. Short cases can have too few samples for a stable P99. Ring bytes are the allocated replay payload only, not total RSS. Repeats report median, minimum and maximum, not statistical confidence intervals.

The training script runs actual CartPole DQN and evaluates a greedy policy on five held-out environment resets at regular learner steps. Asynchronous scheduling changes the number and age of collected transitions; the script logs them. Compare both environment steps and wall time, and do not claim a causal training speedup without controlling replay ratio and repeating across seeds. CPU results do not establish accelerator utilization.

The measured results are reported in `RESULTS.md`. Older measurements in `results/initial/` were taken before eliminating a redundant NumPy sampling copy; they are retained for transparency, not combined with the current results.

## Scope / limitations

This is a single-host, multi-process prototype, not a multi-node distributed runtime. One coarse inter-process lock is deliberately conservative. Native copies may be slower than NumPy; a negative result is meaningful. No production reliability or exactly-once semantics are claimed. Checkpoint/recovery, a hard flush timer, resource profiling and multi-host transport are future work. The current adaptive policy is a simple heuristic, not a claim of research novelty.

## Public background

- Horgan et al., [Distributed Prioritized Experience Replay](https://arxiv.org/abs/1803.00933).
- Cassirer et al., [Reverb: A Framework For Experience Replay](https://arxiv.org/abs/2102.04736).
- Espeholt et al., [SEED RL](https://arxiv.org/abs/1910.06591).

RolloutFlow is an independent educational implementation, not a reproduction of any proprietary system.

To reproduce the entire small benchmark and training matrix sequentially, run `bash run_experiments.sh`. It rewrites the current results files, so retain the supplied CSVs separately before rerunning.
