"""Resumable, randomized experiment suites for the technical report.

Every case runs in its own process. Cases are blocked by seed and shuffled
inside each block, so slow drift of the host (thermal state, background load)
is spread over all configurations instead of biasing whichever ran last.
Finished cases are skipped, so an interrupted suite continues where it stopped.
"""
import argparse
import csv
import json
import os
import pickle
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

STRICT = {"actors": 4, "steps": 1000, "env_steps": 10000, "capacity": 10000,
          "eval_every": 1000}
LONG = {"actors": 4, "steps": 10000, "env_steps": 60000, "capacity": 60000,
        "eval_every": 500}
OPEN = {"steps": 4000, "env_steps": 0, "capacity": 50000, "eval_every": 4000,
        "actor_delay_ms": 0.0}
LAYOUTS = ("per_tensor", "flat")
# The bottleneck map crosses simulator cost with learner cost. Each cell runs
# the unoptimized system and then applies one optimization at a time. Three
# Actors plus the learner match the four cores of the test host.
MAP = {"actors": 3, "steps": 500, "env_steps": 5000, "capacity": 5000,
       "eval_every": 500, "actor_delay_ms": 0.0}
MAP_WORK = (0, 1500, 5000, 15000, 50000)
MAP_LEARNERS = ((64, 64), (64, 1024), (256, 64), (1024, 64))  # (hidden, batch)
MAP_SYSTEMS = (("sharded", "per_tensor"), ("native_sharded", "per_tensor"),
               ("sharded", "flat"))


def suites():
    """name -> (number of seeds, list of configurations)."""
    return {
        # One budget with and without a 0.2 ms sleep per environment step,
        # which decides whether Actors or the learner are critical.
        "strict": (10, [dict(STRICT, mode=m, parameter_layout=p, actor_delay_ms=d)
                        for d in (0.2, 0.0)
                        for m in ("shared", "sharded", "native_sharded")
                        for p in LAYOUTS]),
        # Long enough to learn: sample efficiency and time to target.
        "long": (10, [dict(LONG, mode=m, parameter_layout=p)
                      for m in ("shared", "sharded", "native_sharded")
                      for p in LAYOUTS]),
        # Unthrottled Actors on a fixed number of cores.
        "scaling": (5, [dict(OPEN, mode=m, actors=a)
                        for m in ("queue", "shared", "native_sharded", "batched")
                        for a in (1, 2, 4, 8)]),
        # Where does sampler speed become visible end to end?
        "learner_batch": (5, [dict(STRICT, mode=m, learner_batch=b)
                              for m in ("shared", "sharded", "native_sharded")
                              for b in (64, 256, 1024)]),
        # Producer/consumer ratio at a fixed learner budget.
        "ratio": (10, [dict(LONG, mode="native_sharded", env_steps=e, capacity=60000)
                       for e in (10000, 30000, 60000, 120000)]),
        "capacity": (10, [dict(LONG, mode="native_sharded", capacity=c)
                          for c in (2000, 10000, 60000)]),
        # Production never stops here: once a finite budget is exhausted there
        # is no fresh data left to select. The last arm gets freshness from a
        # smaller buffer instead of a filter.
        "freshness": (10, [dict(LONG, mode="native_sharded", env_steps=0,
                                max_policy_lag=lag, capacity=capacity)
                           for lag, capacity in ((0, 60000), (1000, 60000),
                                                 (3000, 60000), (0, 10000))]),
        "faults": (10, [dict(STRICT, steps=4000, eval_every=4000, env_steps=30000,
                             capacity=30000, mode=m, failure_kind=k,
                             inject_failure_step=1000)
                        for m in ("shared", "native_sharded")
                        for k in ("safe", "sigkill")]),
        "bottleneck_map": (5, [dict(MAP, mode=m, parameter_layout=p, env_work=w,
                                    hidden=h, learner_batch=b)
                               for w in MAP_WORK for h, b in MAP_LEARNERS
                               for m, p in MAP_SYSTEMS]),
        # A real environment whose step integrates an ODE, without added work.
        "acrobot": (10, [dict(STRICT, env="Acrobot-v1", actors=3, actor_delay_ms=0.0, mode=m,
                              parameter_layout=p)
                         for m, p in MAP_SYSTEMS + (("native_sharded", "flat"),)]),
        "standby": (10, [dict(STRICT, steps=4000, eval_every=4000, env_steps=30000,
                              capacity=30000, mode="native_sharded",
                              failure_kind="sigkill", inject_failure_step=1000,
                              standby=n) for n in (0, 1)]),
        "checkpoint": (5, [dict(STRICT, mode="native_sharded", capacity=c, env_steps=c,
                                actor_delay_ms=0.0, checkpoint_every=100)
                           for c in (10000, 50000, 200000)]),
    }


def environment():
    import gymnasium
    import torch

    model = ""
    if Path("/proc/cpuinfo").exists():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                model = line.split(":", 1)[1].strip()
                break
    return {"platform": platform.platform(), "machine": platform.machine(),
            "cpu_model": model or platform.processor(), "logical_cpus": os.cpu_count(),
            "python": platform.python_version(), "numpy": np.__version__,
            "torch": torch.__version__, "gymnasium": gymnasium.__version__,
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "")}


def _flatten(profile):
    actors = profile["actors"]
    steps = max(1, sum(a["steps"] for a in actors))
    row = {f"learner_{k}_s": v for k, v in profile["learner_phases_s"].items()}
    row.update(learner_wall_s=profile["learner_wall_s"],
               learner_cpu_s=profile["learner_cpu_s"],
               learner_rss_mb=profile["learner_max_rss_mb"],
               actor_rss_mb=max(a["max_rss_mb"] for a in actors),
               actor_cpu_s=sum(a["cpu"] for a in actors),
               actor_startup_s=max(a["startup"] for a in actors),
               actor_wall_s=max(a["wall"] for a in actors),
               replay_bytes=profile["replay_bytes"])
    for name in ("reserve", "params", "infer", "env", "record", "insert", "pace"):
        row[f"actor_{name}_us"] = 1e6 * sum(a[name] for a in actors) / steps
    row.update({f"replay_{k}": v for k, v in profile["replay_profile"].items()
                if k != "shards"})
    return row


def _append(path, rows):
    if not rows:
        return
    fresh = not path.exists()
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        if fresh:
            writer.writeheader()
        writer.writerows(rows)


def _command(config, seed, directory, extra=()):
    command = [sys.executable, "-m", "rolloutflow.train", "--device", "cpu",
               "--seed", str(seed), "--out", f"{directory}/run.csv",
               "--profile-out", f"{directory}/run.json"]
    for key, value in config.items():
        command += ["--" + key.replace("_", "-"), str(value)]
    return command + list(extra)


def run_case(suite, case_id, config, seed, order, out):
    base = {"case": f"{case_id}-{seed}", "order": order, **config, "seed": seed}
    with tempfile.TemporaryDirectory() as directory:
        extra = ["--checkpoint", f"{directory}/state.ckpt"] if suite == "checkpoint" else []
        subprocess.run(_command(config, seed, directory, extra), check=True,
                       stdout=subprocess.DEVNULL)
        with open(f"{directory}/run.csv") as handle:
            curve = list(csv.DictReader(handle))
        with open(f"{directory}/run.json") as handle:
            profile = json.load(handle)
        row = {**base, **{k: v for k, v in curve[-1].items() if k not in base},
               **_flatten(profile)}
        if suite == "checkpoint":
            size = os.path.getsize(f"{directory}/state.ckpt")
            row.update(checkpoint_mb=size / 2 ** 20, **_learner_recovery(
                config, seed, directory))
    if suite in ("faults", "standby"):
        faults = profile["faults"]
        if len(faults) != 1:
            raise RuntimeError(f"expected one fault, observed {len(faults)}")
        row.update({f"fault_{k}": v for k, v in faults[0].items()})
        origin = faults[0]["fault_time"]
        # One point per 10 ms bin around the fault is enough for a rate curve.
        trace, last = [], None
        for t, total in profile["trace"]:
            tick = int((t - origin) // 0.01)
            if tick != last and -100 <= tick <= 300:
                trace.append({"case": base["case"], "t_s": round(t - origin, 4),
                              "committed": total})
                last = tick
        _append(out / f"{suite}_trace.csv", trace)
    if len(curve) > 1:
        keep = ("step", "pipeline_s", "inserted", "eval_reward", "mean_policy_lag",
                "policy_lag_p95", "fresh_fraction")
        _append(out / f"{suite}_curve.csv",
                [{"case": base["case"], **{k: point[k] for k in keep}} for point in curve])
    # The summary row is written last: its presence marks the case as complete.
    _append(out / f"{suite}.csv", [row])
    return row


def _learner_recovery(config, seed, directory):
    """SIGKILL the learner process, resume, and time until it can update again."""
    config = dict(config, steps=1_000_000, eval_every=1_000_000, env_steps=0)
    path = Path(directory) / "state.ckpt"
    path.unlink()
    learner = subprocess.Popen(
        _command(config, seed, directory, ["--checkpoint", str(path)]),
        stdout=subprocess.DEVNULL)
    deadline = time.monotonic() + 60
    while not path.exists() and time.monotonic() < deadline and learner.poll() is None:
        time.sleep(0.01)
    time.sleep(0.5)
    learner.kill()
    learner.wait()
    before = time.monotonic()
    resumed = subprocess.Popen(
        _command(config, seed, directory, ["--resume", str(path)]),
        stdout=subprocess.PIPE, text=True)
    line = resumed.stdout.readline()
    elapsed = time.monotonic() - before
    resumed.kill()
    resumed.wait()
    if not line.startswith("resumed at step"):
        raise RuntimeError("learner did not resume")
    return {"learner_recovery_s": elapsed, "resumed_step": int(line.split()[-1])}


def serialization_costs(out, repeats=10, calls=2000):
    """Per-row cost of pickling versus writing directly to shared replay."""
    import multiprocessing as mp

    from .replay import ReplayRing

    rows = []
    cases = [(r, w, b) for r in range(repeats) for w in (15, 512) for b in (1, 32)]
    np.random.default_rng(7).shuffle(cases)
    for repeat, width, batch in cases:
        data = np.random.default_rng(repeat).random((batch, width))
        ring = ReplayRing(mp.get_context("spawn"), 4096, width)
        t0 = time.perf_counter()
        for _ in range(calls):
            pickle.loads(pickle.dumps(data, protocol=pickle.HIGHEST_PROTOCOL))
        t1 = time.perf_counter()
        for _ in range(calls):
            ring.insert(data)
        t2 = time.perf_counter()
        rows.append({"repeat": repeat, "width": width, "batch": batch, "calls": calls,
                     "pickle_us_per_row": (t1 - t0) * 1e6 / calls / batch,
                     "ring_insert_us_per_row": (t2 - t1) * 1e6 / calls / batch,
                     "ring_copy_us_per_row": ring.copy_ns.value / 1e3 / calls / batch})
    Path(out / "serialization.csv").unlink(missing_ok=True)
    _append(out / "serialization.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suites", nargs="+", default=list(suites()),
                        choices=list(suites()) + ["serialization"])
    parser.add_argument("--seeds", type=int, help="override the number of seeds")
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--time-budget-s", type=float, default=0,
                        help="stop starting new cases after this long; rerun to continue")
    args = parser.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "environment.json", "w") as handle:
        json.dump(environment(), handle, indent=2)
        handle.write("\n")
    started = time.monotonic()
    remaining = 0
    for suite in args.suites:
        if suite == "serialization":
            serialization_costs(out)
            continue
        seeds, configs = suites()[suite]
        plan = []
        for seed in range(args.seeds or seeds):
            block = [(i, config, seed) for i, config in enumerate(configs)]
            np.random.default_rng([42, seed]).shuffle(block)
            plan += block
        done = set()
        if (out / f"{suite}.csv").exists():
            with open(out / f"{suite}.csv") as handle:
                done = {row["case"] for row in csv.DictReader(handle)}
        for order, (index, config, seed) in enumerate(plan):
            if f"{index}-{seed}" in done:
                continue
            if args.time_budget_s and time.monotonic() - started > args.time_budget_s:
                remaining += 1
                continue
            row = run_case(suite, index, config, int(seed), order, out)
            print(suite, order + 1, "/", len(plan), config["mode"], seed,
                  f"pipeline={float(row['pipeline_s']):.2f}s",
                  f"reward={float(row['eval_reward']):.0f}", flush=True)
    print(f"remaining cases: {remaining}")


if __name__ == "__main__":
    main()
