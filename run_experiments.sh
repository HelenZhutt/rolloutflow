#!/usr/bin/env bash
# Regenerate results/ and the technical report (about 110 minutes on 4 cores).
# Interrupted training suites resume; move results/ away first for a clean run.
# Close other applications: the suites measure wall time.
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python build_native.py
python -m pytest -q
python -m rolloutflow.experiments
python -m rolloutflow.experiments --suites serialization
python -m rolloutflow.contention --actors 1 2 4 8 --repeats 10 --out results/contention.csv
python -m rolloutflow.native_benchmark --capacity 8192 --width 15 --shards 4 --batches 32 64 256 1024 --iterations 1000 --repeats 10 --out results/native_sampling.csv
python -m rolloutflow.collector_diagnosis --repeats 5
python -m rolloutflow.kill_stress --rounds 50 --seeds 4
python -m rolloutflow.figures
python -m rolloutflow.report
