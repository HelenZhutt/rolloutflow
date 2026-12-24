# RolloutFlow

[![test](https://github.com/HelenZhutt/rolloutflow/actions/workflows/ci.yml/badge.svg)](https://github.com/HelenZhutt/rolloutflow/actions/workflows/ci.yml)

A single-host, multi-process actor–learner system for studying experience replay: shared-memory transport, lock sharding, C++ sampling, flow control and recovery from killed processes. It trains a real DQN on CartPole. The subject is systems behavior, not a new RL algorithm.

## The question

Version 0.5 cut lock waiting by 90% and made sampling up to 8× faster in isolation (2.2× at the batch size used for training). Training took exactly as long as before. Version 0.6 explains why, then speeds up the part that was actually slow.

![Learner time breakdown](results/v06/critical_path.png)

- **Actors were on the critical path.** They slept 0.2 ms per step, so every learner-side gain became idle time (grey).
- **Once the learner is critical, optimizer dispatch is the largest removable cost.** Keeping all parameters in one flat tensor cuts 10,000-update training time by 15–20%, with unchanged Adam arithmetic.
- **The C++ sampler matters at large batches.** It is 11.6× faster in isolation at batch 1,024, which becomes 1.42× end to end. At batch 64 the gain is hidden.
- **Sharding is unnecessary at this scale.** A single global lock is never measurably slower than C++ shards in the training suites.
- **One queue message per transition starves the learner through the GIL**: 48 updates/s, versus 1,600 when the same collector runs in its own process.

Methods, confidence intervals and limitations are in the [technical report](TECHNICAL_REPORT.md).

## Recovery from SIGKILL

`multiprocessing.Lock` is not robust: if its holder is killed, every other process waits forever. RolloutFlow records lock ownership and a write-ahead marker, so a supervisor thread can release the lock, roll back a half-written batch, refund lost steps and restart the Actor.

| | Result |
|---|---|
| Random SIGKILLs under write stress | 800 |
| Kills that abandoned a held lock | 308, all recovered |
| Torn rows seen by a concurrent reader | 0 of 31.5 million |
| Kill to first new transition | 77 ms (C++ shards, mean of 10 runs) |

![Throughput recovery](results/v06/recovery.png)

## Architecture

```mermaid
flowchart LR
  A[Actor processes<br/>CartPole + NumPy inference] -->|batches| R[Shared-memory replay<br/>global or sharded]
  R -->|C++ sampling| L[DQN learner<br/>flat-parameter Adam]
  L -->|versioned weights| A
  S[Supervisor thread] -->|detect, repair, refund, restart| A
  S -.->|recover locks and torn rows| R
  L --> C[(Atomic checkpoint)]
```

| Replay mode | Transport | Locking | Sampling |
|---|---|---|---|
| `shared`, `native` | shared memory | one global lock | NumPy, C++ |
| `sharded`, `native_sharded`, `per_actor` | shared memory | one lock per shard | NumPy, C++, NumPy |
| `queue`, `batched`, `adaptive` | `multiprocessing.Queue` | one global lock | NumPy |

Sharded sampling weights each shard by its occupancy, so every stored row is equally likely. See [ARCHITECTURE.md](ARCHITECTURE.md).

## Run

Linux or macOS, Python 3.10+, a C++17 compiler. No GPU is needed.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e '.[dev]'
python -m pytest -q
export OMP_NUM_THREADS=1

# Train, and write a phase breakdown
python -m rolloutflow.train --mode native_sharded --actors 4 --steps 10000 \
  --env-steps 60000 --capacity 60000 --device cpu --profile-out profile.json

# Kill an Actor at an arbitrary instruction during training
python -m rolloutflow.train --mode native_sharded --actors 4 --env-steps 10000 \
  --inject-failure-step 500 --failure-kind sigkill --device cpu
```

`bash run_experiments.sh` reproduces every result in the report. Checkpoints use pickle; load only files you trust.

## Scope

One host, one small network, one simple environment, measured in a 4-vCPU Linux VM on Apple silicon. The project does not claim multi-node training, lock-free replay, exactly-once delivery, production-grade fault tolerance or accelerator performance. SIGKILL recovery covers Actors in shared-memory modes; learner recovery restarts from the last checkpoint.

## Background

- Horgan et al., [Distributed Prioritized Experience Replay](https://arxiv.org/abs/1803.00933)
- Cassirer et al., [Reverb: A Framework For Experience Replay](https://arxiv.org/abs/2102.04736)
- Espeholt et al., [SEED RL](https://arxiv.org/abs/1910.06591)

RolloutFlow is an independent educational implementation. Reports for v0.1–v0.5 are in [docs/archive](docs/archive).
