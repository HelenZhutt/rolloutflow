# Experiment protocol

`bash run_experiments.sh` runs everything. Suites are defined in `rolloutflow/experiments.py`.

| Suite | Question | Seeds |
|---|---|---:|
| `strict` | Which process is on the critical path at the v0.5 budget? | 10 |
| `long` | Do system changes affect 10,000-update training time or learning? | 10 |
| `learner_batch` | When does sampler speed become visible end to end? | 5 |
| `scaling` | What do more Actors do on a fixed number of cores? | 5 |
| `ratio`, `capacity` | How do data volume and buffer size affect learning? | 10 |
| `freshness` | Is filtering old data better than using a smaller buffer? | 10 |
| `faults` | How long does recovery from a failed Actor take? | 10 |
| `checkpoint` | What do checkpoints and learner restarts cost? | 5 |
| `serialization` | How does pickling compare with a shared-memory insert? | 10 |

Separate programs: `contention` (saturated writers), `native_benchmark` (isolated sampler), `collector_diagnosis` (cause of the queue collapse) and `kill_stress` (SIGKILL while holding locks).

## Rules

- Each training run is a fresh process. Configurations are shuffled within seed blocks.
- Intervals are 95% percentile bootstraps over seeds. Ratios resample paired seed blocks.
- Environment steps and learner updates are fixed whenever two implementations are compared. `scaling` and `freshness` fix updates only.
- Phase times are per process. Learner phases are consecutive and add up; Actor times overlap them and are never added.
- Time-to-target uses a mean evaluation reward of 195 over five episodes, chosen after a one-seed pilot and before the full runs, checked every 500 updates. Runs that miss the target are counted, not dropped.
- Compare configurations within a suite only. The effective length of short sleeps changed between suites on the test host.
- A microbenchmark speedup is never reported as a training speedup.

## Data

`results/v06/<suite>.csv` has one row per run with its configuration, seed, execution order and phase profile. `*_curve.csv` holds evaluation curves, `faults_trace.csv` commit progress around each failure, and `environment.json` the host and library versions. Files directly under `results/` belong to v0.1–v0.5 and are not used by the current report.
