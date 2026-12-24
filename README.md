# RolloutFlow

[![test](https://github.com/HelenZhutt/rolloutflow/actions/workflows/ci.yml/badge.svg)](https://github.com/HelenZhutt/rolloutflow/actions/workflows/ci.yml)

A single-host, multi-process actor–learner system for studying experience replay: shared-memory transport, lock sharding, C++ sampling, flow control and recovery from killed processes. It trains a DQN on CartPole and Acrobot. The subject is systems behavior, not a new RL algorithm.

## The question

Lock sharding removes most lock waiting, and C++ sampling is up to 11.6× faster than NumPy. In the project's first training benchmark, neither made training faster. When is replay worth optimizing?

![Bottleneck map](results/bottleneck_map.png)

Each cell is a real training workload. Left: how long the learner waits for data. Middle and right: the measured end-to-end speedup from one optimization.

- **The bottleneck is predictable.** Pipeline time ≈ max(Actor production time, learner compute time). This predicts 12 held-out workloads with a median error of 1% and a maximum of 12%.
- **C++ sampling pays off with large batches and cheap simulators**: 1.35–1.47× end to end at batch 1,024, about nothing once a step costs 1 ms.
- **For small networks, optimizer dispatch costs more than replay.** Keeping parameters in one flat tensor gives up to 1.19×. At 1M parameters it is 2–3% slower, so it is not a universal win.
- **Both help on Acrobot**, with no artificial delay: 1.30× combined.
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
| Kill to first new transition, cold start | 77 ms (mean of 10 runs) |
| Kill to first new transition, warm standby | 8.9 ms (mean of 10 runs) |

![Throughput recovery](results/recovery.png)

## Architecture

```mermaid
flowchart LR
  A[Actor processes<br/>environment + NumPy inference] -->|batches| R[Shared-memory replay<br/>global or sharded]
  R -->|C++ sampling| L[DQN learner<br/>flat-parameter Adam]
  L -->|versioned weights| A
  S[Supervisor thread] -->|detect, repair, refund, restart| A
  S -.->|recover locks and torn rows| R
  W[Warm standby] -.->|takes over| A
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
  --inject-failure-step 500 --failure-kind sigkill --standby 1 --device cpu
```

`bash run_experiments.sh` reproduces every result in the report. Checkpoints use pickle; load only files you trust.

## Scope

One host, small networks and two simple environments, measured in a 4-vCPU Linux VM on Apple silicon. The project does not claim multi-node training, lock-free replay, exactly-once delivery, production-grade fault tolerance or accelerator performance. SIGKILL recovery covers Actors in shared-memory modes; learner recovery restarts from the last checkpoint.

## Background

- Horgan et al., [Distributed Prioritized Experience Replay](https://arxiv.org/abs/1803.00933)
- Cassirer et al., [Reverb: A Framework For Experience Replay](https://arxiv.org/abs/2102.04736)
- Espeholt et al., [SEED RL](https://arxiv.org/abs/1910.06591)

RolloutFlow is an independent educational implementation. Released under the [MIT License](LICENSE).
