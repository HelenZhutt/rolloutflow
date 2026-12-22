#!/usr/bin/env bash
# Sequential experiments; avoid running training alongside the synthetic benchmark.
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python build_native.py
python -m pytest -q
python -m rolloutflow.benchmark --modes queue batched shared native --actors 1 4 8 --widths 16 512 --records 5000 --repeats 3 --out results/steady.csv
python -m rolloutflow.summarize results/steady.csv --out results/steady_summary.csv
python -m rolloutflow.benchmark --modes batched adaptive --actors 1 4 --widths 16 --records 2000 --repeats 3 --workload bursty --out results/bursty.csv
python -m rolloutflow.summarize results/bursty.csv --out results/bursty_summary.csv
for mode in queue native; do
    for seed in 0 1 2; do
        python -m rolloutflow.train --mode "$mode" --steps 3000 --seed "$seed" --out "results/train_${mode}_${seed}.csv"
    done
done
python -m rolloutflow.plot benchmark results/steady.csv results/steady.png
python -m rolloutflow.plot benchmark results/bursty.csv results/bursty.png
python -m rolloutflow.plot training 'results/train_*_[012].csv' results/training.png
