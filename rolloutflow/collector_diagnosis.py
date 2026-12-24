"""Why does per-transition queueing stall the learner?

The collector is a thread of the learner process. Three variants isolate the
mechanism while Actors, queue and replay stay identical:

* ``thread``: the production configuration;
* ``thread_fast_switch``: CPython's GIL switch interval reduced 100x;
* ``process``: the same loop in its own process, with its own GIL.
"""
import argparse
import csv
import json
import os
import sys
import tempfile

import numpy as np

from . import train, transport

VARIANTS = ("thread", "thread_fast_switch", "process")


def _collect(shared_transport):
    while True:
        rows = shared_transport.queue.get()
        shared_transport.ring.insert(rows, producer=int(rows[0, -1]))


class ProcessCollector:
    """Diagnostic only: terminated, not drained, at the end of a run."""

    error = None

    def __init__(self, shared_transport):
        import multiprocessing as mp

        self.process = mp.get_context("spawn").Process(
            target=_collect, args=(shared_transport,), daemon=True)

    def start(self):
        self.process.start()

    def close(self):
        self.process.terminate()
        self.process.join()


def run(variant, mode, seed, steps):
    interval = sys.getswitchinterval()
    train.Collector = ProcessCollector if variant == "process" else transport.Collector
    if variant == "thread_fast_switch":
        sys.setswitchinterval(interval / 100)
    try:
        with tempfile.TemporaryDirectory() as directory:
            args = train.build_parser().parse_args([
                "--mode", mode, "--actors", "4", "--steps", str(steps),
                "--eval-every", str(steps), "--actor-delay-ms", "0", "--device", "cpu",
                "--capacity", "50000", "--seed", str(seed),
                "--out", f"{directory}/run.csv", "--profile-out", f"{directory}/run.json"])
            train.run_training(args)
            with open(args.out) as handle:
                row = list(csv.DictReader(handle))[-1]
            with open(args.profile_out) as handle:
                profile = json.load(handle)
    finally:
        sys.setswitchinterval(interval)
        train.Collector = transport.Collector
    compute = sum(profile["learner_phases_s"][k]
                  for k in ("convert", "forward", "backward", "optimizer"))
    return {"variant": variant, "mode": mode, "actors": 4, "seed": seed, "steps": steps,
            "updates_per_s": float(row["updates_per_s"]),
            "env_steps_per_s": float(row["env_steps_per_s"]),
            "compute_us_per_update": 1e6 * compute / steps,
            "sample_wait_ms": profile["replay_profile"]["sample_wait_ms"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--out", default="results/v06/collector_diagnosis.csv")
    args = parser.parse_args()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    cases = [(v, m, r) for r in range(args.repeats) for v in VARIANTS
             for m in ("queue", "batched")]
    np.random.default_rng(42).shuffle(cases)
    with open(args.out, "w", newline="") as handle:
        writer = None
        for variant, mode, seed in cases:
            row = run(str(variant), str(mode), int(seed), args.steps)
            if writer is None:
                writer = csv.DictWriter(handle, fieldnames=list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            handle.flush()


if __name__ == "__main__":
    main()
