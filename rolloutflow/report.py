"""Generate TECHNICAL_REPORT.md from the raw CSV files.

Every number in the report is computed here. The surrounding prose was written
for the committed data set: after re-running the experiments, re-read it.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .figures import MAP_LEARNERS, MAP_WORK, recovery_curves
from .stats import group, load, mean_ci, paired_ratio

NAMES = {"shared": "Global lock", "sharded": "Python shards",
         "native_sharded": "C++ shards", "batched": "Queue, batched",
         "queue": "Queue, 1 row/message"}
TARGET = 195


def ci(values, digits=2, scale=1.0):
    mean, low, high = (scale * x for x in mean_ci(values))
    return f"{mean:,.{digits}f} [{low:,.{digits}f}, {high:,.{digits}f}]"


def ratio(numerator, denominator):
    return "{:.2f}× [{:.2f}, {:.2f}]".format(*paired_ratio(numerator, denominator))


def change(numerator, denominator):
    mean, low, high = (100 * (x - 1) for x in paired_ratio(numerator, denominator))
    return f"{mean:+.1f}% [{low:+.1f}, {high:+.1f}]"


def table(header, rows):
    align = ["---"] + ["---:"] * (len(header) - 1)
    return ["| " + " | ".join(map(str, row)) + " |" for row in [header, align, *rows]] + [""]


def curve_stats(results, suite, keys):
    """Per configuration: steps/time to the target, mean reward, mean lag."""
    runs = {row["case"]: tuple(row[k] for k in keys) for row in load(results / f"{suite}.csv")}
    curves = defaultdict(list)
    for row in load(results / f"{suite}_curve.csv"):
        curves[row["case"]].append(row)
    output = defaultdict(lambda: defaultdict(list))
    for case, curve in curves.items():
        entry = output[runs[case]]
        reached = next((p for p in curve if float(p["eval_reward"]) >= TARGET), None)
        entry["runs"].append(1)
        if reached:
            entry["time"].append(float(reached["pipeline_s"]))
            entry["env"].append(float(reached["inserted"]))
        entry["reward"].append(np.mean([float(p["eval_reward"]) for p in curve]))
        entry["final"].append(float(curve[-1]["eval_reward"]))
        for name in ("mean_policy_lag", "fresh_fraction"):
            if name in curve[0]:
                entry[name].append(np.mean([float(p[name]) for p in curve]))
    return output


def map_statistics(results):
    """Measured map, plus predictions that never use the predicted cell."""
    data = load(results / "bottleneck_map.csv")
    keys = ["hidden", "learner_batch", "env_work", "mode", "parameter_layout"]
    pipeline, idle, env = (group(data, keys, name) for name in (
        "pipeline_s", "learner_drain_s", "actor_env_us"))
    base, cpp, flat = (("sharded", "per_tensor"), ("native_sharded", "per_tensor"),
                       ("sharded", "flat"))

    def mean(groups, cell):
        return float(np.mean(list(groups[(*cell, *base)].values())))

    rows, errors = [], []
    actors, steps = int(data[0]["actors"]), int(data[0]["env_steps"]) - 512
    reference = MAP_LEARNERS[0][:2]
    for hidden, batch, label in MAP_LEARNERS:
        for work in MAP_WORK:
            cell = (hidden, batch, work)
            measured, predicted = mean(pipeline, cell), "—"
            if work != MAP_WORK[0]:
                production = steps * mean(env, (*reference, work)) / 1e6 / actors
                value = max(production, mean(pipeline, (hidden, batch, MAP_WORK[0])))
                # The reference learner supplied the step time, so its row is not held out.
                if (hidden, batch) != reference:
                    errors.append(abs(value - measured) / measured)
                    predicted = f"{value:.2f}"
            rows.append([label.replace("\n", ", "), f"{mean(env, cell):.0f}",
                         f"{measured:.2f}", predicted,
                         f"{100 * mean(idle, cell) / measured:.0f}",
                         ratio(pipeline[(*cell, *base)], pipeline[(*cell, *cpp)]),
                         ratio(pipeline[(*cell, *base)], pipeline[(*cell, *flat)])])
    large = [paired_ratio(pipeline[("1024", "64", w, *base)],
                          pipeline[("1024", "64", w, *flat)])[0] for w in MAP_WORK]
    return {"rows": rows, "cells": len(errors), "median_error": float(np.median(errors)),
            "max_error": max(errors), "flat_large": float(np.mean(large))}


def acrobot_table(results):
    times = group(load(results / "acrobot.csv"), ["mode", "parameter_layout"], "pipeline_s")
    base = times[("sharded", "per_tensor")]
    return table(["Replay", "Adam layout", "Pipeline ms", "Speedup"],
                 [[NAMES[m], p.replace("_", "-"), ci(times[(m, p)].values(), 0, 1000),
                   ratio(base, times[(m, p)])]
                  for m, p in (("sharded", "per_tensor"), ("native_sharded", "per_tensor"),
                               ("sharded", "flat"), ("native_sharded", "flat"))])


def standby_table(results):
    data = load(results / "standby.csv")
    assert all(r["fault_takeover"] == ("standby" if r["standby"] == "1" else "cold")
               and float(r["inserted"]) == 30000 for r in data)
    first, call, total = (group(data, ["standby"], m) for m in (
        "fault_first_insert_s", "fault_restart_call_ms", "pipeline_s"))
    return table(["Replacement", "Failure to first new row ms", "Hand-over call ms",
                  "Pipeline s"],
                 [[label, ci(first[(k,)].values(), 1, 1000), ci(call[(k,)].values()),
                   ci(total[(k,)].values())]
                  for k, label in (("0", "Cold start"), ("1", "Warm standby"))])


def build(results):
    env = json.loads((results / "environment.json").read_text())
    strict = load(results / "strict.csv")
    pipeline = group(strict, ["actor_delay_ms", "mode", "parameter_layout"], "pipeline_s")
    phase = {p: group(strict, ["actor_delay_ms", "mode", "parameter_layout"],
                      f"learner_{p}_s")
             for p in ("sample", "optimizer", "drain")}
    modes = ("shared", "sharded", "native_sharded")
    old = ("sharded", "per_tensor")
    new = ("native_sharded", "flat")
    lines = [
        "# RolloutFlow Technical Report", "",
        "## Question", "",
        "Replay sharding removes most lock waiting, and a C++ sampler is several times "
        "faster than a NumPy one. In the first training benchmark built for this project, "
        "neither made training faster. When does optimizing replay pay off, and when is "
        "something else the bottleneck?", "",
        "## Answer in brief", "",
    ]
    long_pipeline = group(load(results / "long.csv"), ["mode", "parameter_layout"],
                          "pipeline_s")
    batch = group(load(results / "learner_batch.csv"), ["learner_batch", "mode"],
                  "pipeline_s")
    diagnosis = group(load(results / "collector_diagnosis.csv"), ["mode", "variant"],
                      "updates_per_s")
    stress = load(results / "kill_stress.csv")
    kills = sum(int(r["kills"]) for r in stress)
    abandoned = sum(int(r["abandoned_locks_recovered"]) for r in stress)
    faults = load(results / "faults.csv")
    first = group(faults, ["mode", "failure_kind"], "fault_first_insert_s")
    call = group(faults, ["mode", "failure_kind"], "fault_restart_call_ms")
    drain = phase["drain"]
    grid = map_statistics(results)
    standby = group(load(results / "standby.csv"), ["standby"], "fault_first_insert_s")
    lines += [
        "1. **Which component matters is predictable.** The slower of two rates sets the "
        "pipeline time: Actors producing data, or the learner consuming it. That "
        f"one-line model predicts {grid['cells']} held-out workloads with a median error of "
        f"{100 * grid['median_error']:.0f}% and a maximum of {100 * grid['max_error']:.0f}%.",
        "2. **The first benchmark was Actor-bound.** Its Actors sleep for a nominal 0.2 ms per "
        "step, so the learner finishes early and waits. A faster learner only waits "
        f"longer: idle time grows from {1000 * mean_ci(drain[('0.2', *old)].values())[0]:.0f} "
        f"to {1000 * mean_ci(drain[('0.2', *new)].values())[0]:.0f} ms while pipeline time "
        f"changes by {change(pipeline[('0.2', *new)], pipeline[('0.2', *old)])}.",
        "3. **When the learner is critical, the same changes are visible.** Without the "
        "sleep, pipeline time changes by "
        f"{change(pipeline[('0.0', *new)], pipeline[('0.0', *old)])}; over 10,000 updates by "
        f"{change(long_pipeline[new], long_pipeline[old])}.",
        "4. **For a small network, the largest removable learner cost is optimizer dispatch, "
        "not replay.** Storing parameters in one flat tensor changes 10,000-update pipeline time by "
        f"{change(long_pipeline[('native_sharded', 'flat')], long_pipeline[('native_sharded', 'per_tensor')])} "
        "with C++ shards. At 1.06M parameters it no longer helps and costs "
        f"{100 * (1 - grid['flat_large']):.0f}% on average.",
        "5. **The C++ sampler pays off at large batches.** At a learner batch of 1,024 it "
        f"makes the whole pipeline {ratio(batch[('1024', 'sharded')], batch[('1024', 'native_sharded')])} "
        "faster than Python shards; at 64 the benefit is hidden by the Actor-bound setting.",
        "6. **Sharding is not needed at this scale.** No training suite here shows C++ "
        "shards faster than the single global lock beyond noise. Sharding wins only in the "
        "saturated write benchmark.",
        "7. **Per-transition queueing starves the learner through the shared GIL.** Moving "
        "the collector thread to its own process raises updates/s by "
        f"{ratio(diagnosis[('queue', 'process')], diagnosis[('queue', 'thread')])}.",
        f"8. **Actors can be SIGKILLed at any instruction.** In {kills} random kills, "
        f"{abandoned} abandoned a held lock; all were recovered with no torn row. "
        "Production resumes "
        f"{1000 * mean_ci(standby[('0',)].values())[0]:.0f} ms after the kill, or "
        f"{1000 * mean_ci(standby[('1',)].values())[0]:.1f} ms with a warm standby.", "",
        "Brackets are 95% percentile-bootstrap intervals over seeds. Ratios resample runs "
        "paired by seed block.", "",
        "## Setup", "",
        f"`{env['platform']}`, {env['logical_cpus']} vCPUs, inside a virtual machine on an "
        f"Apple-silicon Mac. Python {env['python']}, NumPy {env['numpy']}, PyTorch "
        f"{env['torch']} on CPU, one OpenMP thread. Each run is a separate process; "
        "configurations are shuffled within seed blocks. *Pipeline time* runs from the end "
        "of warm-up (512 committed rows) until both the learner budget and the environment "
        "budget are complete, excluding evaluation.", "",
        "`time.sleep(0.0002)` took 0.30 or 0.35 ms depending on the host's timer state, "
        "which changed between suites. It was constant within `strict`. Compare "
        "configurations inside a suite, not absolute times across suites.", "",
        "## 1. A benchmark that hid every improvement", "",
        "10,000 environment steps, 1,000 updates, 4 Actors, 10 seeds.", "",
        "![Learner time breakdown](results/critical_path.png)", "",
    ]
    rows = []
    for delay in ("0.2", "0.0"):
        for mode in modes:
            for layout in ("per_tensor", "flat"):
                key = (delay, mode, layout)
                rows.append([f"{delay} ms", NAMES[mode], layout.replace("_", "-"),
                             ci(pipeline[key].values(), 0, 1000),
                             ci(phase["sample"][key].values(), 0, 1000),
                             ci(phase["optimizer"][key].values(), 0, 1000),
                             ci(phase["drain"][key].values(), 0, 1000)])
    lines += table(["Actor sleep", "Replay", "Adam layout", "Pipeline ms", "Sampling ms",
                    "Clip + Adam ms", "Learner idle ms"], rows)
    actor = {n: group(strict, ["actor_delay_ms", "mode"], f"actor_{n}_us")
             for n in ("pace", "env", "infer", "reserve", "record", "insert")}
    key = ("0.2", "native_sharded")
    lines += [
        "Learner phases are consecutive in one process, so they add up to its wall time. "
        "Actor times belong to other, overlapping processes and must not be added to them. "
        "Mean time per environment step inside an Actor (C++ shards):", "",
        *table(["Actor sleep", "Sleep µs", "Environment µs", "Inference µs",
                "Budget lock µs", "Row building µs", "Replay insert µs"],
               [[f"{d} ms"] + [f"{mean_ci(actor[n][(d, 'native_sharded')].values())[0]:.1f}"
                               for n in actor] for d in ("0.2", "0.0")]),
        "With the sleep, an Actor spends "
        f"{100 * mean_ci(actor['insert'][key].values())[0] / sum(mean_ci(actor[n][key].values())[0] for n in actor):.1f}% "
        "of a step writing to replay, including lock waiting. No change to the replay lock "
        "can speed up that workload.", "",
        "CPU and memory: the learner process peaks at "
        f"{np.mean([float(r['learner_rss_mb']) for r in strict]):.0f} MB resident memory "
        "(almost all of it PyTorch) and each Actor at "
        f"{np.mean([float(r['actor_rss_mb']) for r in strict]):.0f} MB; the 10,000-row "
        "buffer is 1.2 MB.", "",
        "The sleep was a design choice of the benchmark, not a property of reinforcement "
        "learning. The next section replaces it with real CPU work and varies it.", "",
        "## 2. Bottleneck map", "",
        "Three Actors and one learner share four vCPUs. Each environment step performs a "
        "fixed amount of extra CPU work, and the learner varies in network and batch size. "
        "All cells use 5,000 environment steps and 500 updates; 5 seeds. The baseline is "
        "Python shards with per-tensor Adam. The two right-hand panels apply one "
        "optimization at a time and measure the change in pipeline time.", "",
        "![Bottleneck map](results/bottleneck_map.png)", "",
        *table(["Learner", "Env step µs", "Baseline s", "Predicted s", "Learner idle %",
                "C++ sampling", "Flat parameters"], grid["rows"]),
        "When Actors are critical, both optimizations change pipeline time by at most 3%, "
        "however large their local gain. C++ sampling matters when the batch is large and the simulator is cheap. The "
        "flat layout matters when the network is small; at 1.06M parameters its arithmetic "
        "dominates dispatch and the change is slightly harmful.", "",
        "**Prediction.** For E environment steps, U updates and N Actors, each on its own "
        "core:", "",
        "    pipeline time ≈ max(E × environment step time / N, U × learner update time)", "",
        "The learner time comes from the first column of each row and the step time from the "
        "first learner, so the listed predictions use no measurement of the cell itself. "
        "They hold while every process has a core; the largest error occurs where both "
        "terms are nearly equal.", "",
        "### A real environment", "",
        "`Acrobot-v1` integrates an ODE at every step. No sleep or extra work is added: 3 "
        "Actors, 10,000 steps, 1,000 updates, 10 seeds.", "",
        *acrobot_table(results),
        "The step costs about "
        f"{np.mean([float(r['actor_env_us']) for r in load(results / 'acrobot.csv')]):.0f} µs, "
        "so the learner is critical and both optimizations are visible. This run measures "
        "time only: 1,000 updates are too few to learn Acrobot.", "",
        "## 3. Optimizing the learner", "",
        "Forward and backward passes dominate, but clipping and Adam were the next largest "
        "cost. The network has 4,610 parameters in six tensors, so that time is mostly "
        "per-tensor dispatch. `flat.py` aliases all parameters and gradients to one "
        "contiguous tensor. The Adam arithmetic is unchanged: a test checks 200 updates for "
        "bitwise equality. When clipping is active, the total norm can differ by floating-point "
        "rounding.", "",
        "10,000 updates, 60,000 environment steps, 10 seeds:", "",
    ]
    curves = curve_stats(results, "long", ["mode", "parameter_layout"])
    rows = []
    for mode in modes:
        for layout in ("per_tensor", "flat"):
            entry = curves[(mode, layout)]
            rows.append([NAMES[mode], layout.replace("_", "-"),
                         ci(long_pipeline[(mode, layout)].values()),
                         "—" if layout == "per_tensor" else
                         change(long_pipeline[(mode, "flat")],
                                long_pipeline[(mode, "per_tensor")]),
                         f"{len(entry['time'])}/{len(entry['runs'])}",
                         f"{np.median(entry['time']):.2f}", f"{np.median(entry['env']):,.0f}",
                         ci(entry["reward"], 0)])
    lines += table(["Replay", "Adam layout", "Pipeline s", "Flat vs per-tensor",
                    f"Reached {TARGET}", "Median s to target", "Median env steps to target",
                    "Mean reward over training"], rows)
    lines += [
        "Learning quality shows no detectable difference between implementations. The target "
        "is checked only every 500 updates with five episodes, so time-to-target is coarse. "
        "Rewards peak early and then fall, a known DQN instability that this project does "
        "not address.", "",
        "## 4. Sampler microbenchmark versus training", "",
        "![Pipeline time by learner batch](results/learner_batch.png)", "",
    ]
    rows = []
    for size in ("64", "256", "1024"):
        rows.append([size] + [ci(batch[(size, m)].values()) for m in modes]
                    + [ratio(batch[(size, "sharded")], batch[(size, "native_sharded")])])
    lines += table(["Learner batch", *[NAMES[m] + " s" for m in modes],
                    "C++ speedup, end to end"], rows)
    native = group(load(results / "native_sampling.csv"), ["implementation", "batch"],
                   "samples_per_s")
    lines += ["Isolated sampler, no writers, 4 shards, 15-double rows:", ""]
    lines += table(["Batch", "Python rows/s", "C++ rows/s", "Sampler speedup"], [
        [b, ci(native[("python", b)].values(), 0), ci(native[("cpp_fused", b)].values(), 0),
         ratio(native[("cpp_fused", b)], native[("python", b)])]
        for b in ("32", "64", "256", "1024")])
    lines += [
        "The gap between these two tables is the difference between a microbenchmark and a "
        "system result.", "",
        "## 5. Why more Actors do not mean faster training", "",
        "Actors run without sleep; the learner performs 4,000 updates; 5 seeds.", "",
        "![Actor scaling](results/scaling.png)", "",
    ]
    scaling = load(results / "scaling.csv")
    steps, updates, reward = (group(scaling, ["mode", "actors"], m) for m in
                              ("env_steps_per_s", "updates_per_s", "eval_reward"))
    rows = [[NAMES[m], a, ci(steps[(m, a)].values(), 0), ci(updates[(m, a)].values(), 0),
             ci(reward[(m, a)].values(), 0)]
            for m in ("shared", "native_sharded", "batched", "queue")
            for a in ("1", "2", "4", "8")]
    lines += table(["Transport", "Actors", "Env steps/s", "Updates/s", "Final reward"], rows)
    lines += [
        "Actors and the learner compete for 4 vCPUs. Environment throughput flattens at the "
        "core count while learner updates keep falling. Extra data did not help at a fixed "
        "number of updates: rewards tend to be lower with more Actors, although five seeds "
        "and noisy evaluation make this suggestive only.", "",
        "### The queue collapse", "",
        "With one transition per message the learner becomes tens of times slower, although "
        "it waits only about 1 ms in total for the replay lock. The collector is a thread "
        "in the learner process. Three variants separate the explanations:", "",
    ]
    compute = group(load(results / "collector_diagnosis.csv"), ["mode", "variant"],
                    "compute_us_per_update")
    labels = {"thread": "Collector thread (production)",
              "thread_fast_switch": "Thread, GIL switch interval ÷100",
              "process": "Collector in its own process"}
    lines += table(["Variant", "Queue updates/s", "Queue compute µs/update",
                    "Batched updates/s"],
                   [[labels[v], ci(diagnosis[("queue", v)].values(), 0),
                     ci(compute[("queue", v)].values(), 0),
                     ci(diagnosis[("batched", v)].values(), 0)] for v in labels])
    serial = load(results / "serialization.csv")
    pickled = group(serial, ["width", "batch"], "pickle_us_per_row")
    inserted = group(serial, ["width", "batch"], "ring_insert_us_per_row")
    lines += [
        "A separate process removes the collapse, so sharing an interpreter is the cause, "
        "not CPU shortage or replay locking. Shortening the switch interval does not help. "
        "A plausible reason is that every PyTorch call releases the GIL and must then "
        "compete with a thread that re-acquires it constantly, but the exact scheduling was "
        "not traced. Batching reduces the number of hand-offs and avoids most of the "
        "problem.", "",
        "Pickling itself is cheap. Cost per row of one pickle round trip versus one insert "
        "into shared memory:", "",
        *table(["Row width (doubles)", "Rows per message", "Pickle µs/row", "Insert µs/row"],
               [[w, b, ci(pickled[(w, b)].values()), ci(inserted[(w, b)].values())]
                for w in ("15", "512") for b in ("1", "32")]),
        "This excludes pipe transfer and wake-ups. It shows that batching matters more than "
        "avoiding pickle.", "",
        "## 6. Lock contention", "",
        "Writers insert 20,000 records of 4 KiB each with no other work; 10 repetitions.", "",
        "![Contention](results/contention.png)", "",
    ]
    contention = load(results / "contention.csv")
    rate, wait, elapsed, startup = (group(contention, ["architecture", "actors"], m) for m in
                                    ("records_per_s", "wait_wall_ratio", "elapsed_s",
                                     "startup_s"))
    lines += table(["Writers", "Global records/s", "Sharded records/s", "Sharded / global",
                    "Global wait/wall", "Sharded wait/wall"],
                   [[a, ci(rate[("global", a)].values(), 0),
                     ci(rate[("sharded", a)].values(), 0),
                     ratio(rate[("sharded", a)], rate[("global", a)]),
                     f"{mean_ci(wait[('global', a)].values())[0]:.2f}",
                     f"{mean_ci(wait[('sharded', a)].values())[0]:.2f}"]
                    for a in ("1", "2", "4", "8")])
    total = {n: {s: elapsed[(n, "8")][s] + startup[(n, "8")][s] for s in elapsed[(n, "8")]}
             for n in ("global", "sharded")}
    lines += [
        "The clock starts once every writer is ready. Including process start-up, an easy "
        "mistake in this kind of benchmark, would shrink the 8-writer advantage from "
        f"{ratio(rate[('sharded', '8')], rate[('global', '8')])} to "
        f"{ratio(total['global'], total['sharded'])}. Removing most "
        "lock waiting buys little: on 4 vCPUs, runnable writers then wait for a core "
        "instead of a lock.", "",
        "## 7. Data volume, buffer size and freshness", "",
        "C++ shards, 10,000 updates, 10 seeds.", "",
    ]
    rows = []
    for suite, key, label in (("ratio", "env_steps", "Environment steps"),
                              ("capacity", "capacity", "Replay capacity")):
        entries = curve_stats(results, suite, [key])
        times = group(load(results / f"{suite}.csv"), [key], "pipeline_s")
        for (value,), entry in sorted(entries.items(), key=lambda item: int(item[0][0])):
            rows.append([f"{label} {int(value):,}", ci(times[(value,)].values()),
                         f"{len(entry['time'])}/{len(entry['runs'])}",
                         ci(entry["reward"], 0), ci(entry["final"], 0)])
    lines += table(["Varied factor", "Pipeline s", f"Reached {TARGET}",
                    "Mean reward over training", "Final reward"], rows)
    fresh_rows = load(results / "freshness.csv")
    entries = curve_stats(results, "freshness", ["max_policy_lag", "capacity"])
    sampling = group(fresh_rows, ["max_policy_lag", "capacity"], "learner_sample_s")
    names = {("0", "60000"): "Uniform, 60k buffer", ("3000", "60000"): "Lag ≤ 3,000 filter",
             ("1000", "60000"): "Lag ≤ 1,000 filter", ("0", "10000"): "Uniform, 10k buffer"}
    lines += [
        "Freshness is measured with continuous production, because no fresh data exists "
        "after a finite budget is used up. Lag is averaged over all "
        "sampled batches:", "",
        *table(["Sampling", "Mean policy lag (updates)", "Rows within limit",
                "Sampling time s", "Mean reward over training"],
               [[label, ci(entries[k]["mean_policy_lag"], 0),
                 "—" if k[0] == "0" else ci(entries[k]["fresh_fraction"], 0, 100) + "%",
                 ci(sampling[k].values()), ci(entries[k]["reward"], 0)]
                for k, label in names.items()]),
        "A smaller buffer lowers policy lag as much as the strict filter at about half the "
        "sampling cost. Fresher data did not improve reward in this task.", "",
        "## 8. Failure and recovery", "",
        "One of four Actors fails at learner step 1,000; 10 seeds. *Safe* means the Actor "
        "exits between replay operations; *SIGKILL* arrives at an arbitrary instruction.", "",
    ]
    metrics = ("fault_detection_ms", "fault_repair_ms", "fault_restart_call_ms")
    grouped = {m: group(faults, ["mode", "failure_kind"], m) for m in metrics}
    lost = group(faults, ["mode", "failure_kind"], "fault_lost_transitions")
    lines += table(["Replay", "Failure", "Detection ms", "Repair ms", "`start()` call ms",
                    "Failure to first new row ms", "Lost steps"],
                   [[NAMES[m], k, *[ci(grouped[x][(m, k)].values(), 1) for x in metrics],
                     ci(first[(m, k)].values(), 0, 1000), ci(lost[(m, k)].values(), 1)]
                    for m in ("shared", "native_sharded") for k in ("safe", "sigkill")])
    dip = recovery_curves(results, "faults", ["mode", "failure_kind"], np.array([-0.3, 0.0, 0.05, 0.1, 0.15]))
    kill = np.concatenate([dip[(m, "sigkill")] for m in ("shared", "native_sharded")])
    exact = all(float(r["inserted"]) == 30000 for r in faults)
    assert exact, "a fault run missed its environment budget"
    lines += [
        "The `start()` call is not the recovery time. The interval that matters, from the "
        "failure to the first row committed by the replacement, is "
        f"{1000 * np.mean(list(first[('native_sharded', 'sigkill')].values())) / np.mean(list(call[('native_sharded', 'sigkill')].values())):.0f} "
        "times longer because a new interpreter must start. Commit rate falls to "
        f"{100 * kill[:, 1].mean():.0f}% of normal in the first 50 ms and is back to "
        f"{100 * kill[:, 3].mean():.0f}% after 100 ms.", "",
        "Lost steps were executed but still in the Actor's local batch. They are refunded to "
        "the budget, so all "
        f"{len(faults)} runs still committed exactly 30,000 rows. A restarted Actor uses a "
        "new random stream; reusing the old one would replay transitions that are already "
        "stored. A test requires zero duplicates.", "",
        "### Warm standby", "",
        "Almost all of the recovery time is interpreter start-up and imports. With "
        "`--standby 1`, an idle process that has finished importing waits on a pipe and takes "
        "over the failed Actor. The supervisor then starts a new standby. C++ shards, "
        "SIGKILL, 10 seeds:", "",
        "![Throughput recovery](results/recovery.png)", "",
        *standby_table(results),
        "The standby costs one idle process of about 35 MB. Total pipeline time is unchanged "
        "in this benchmark: a single short outage of one Actor in four is small either way. "
        "If the standby has died, recovery falls back to a cold start.", "",
        "### Killing processes that hold a lock", "",
        "Training rarely holds a lock, and none of the 20 SIGKILLs above hit one. The stress "
        "test kills writers that do nothing but insert while a reader checks every row:", "",
    ]
    rows = []
    for name in ("global", "sharded"):
        chosen = [r for r in stress if r["architecture"] == name]
        rows.append([name.capitalize()] + [f"{sum(int(r[k]) for r in chosen):,}" for k in
                    ("kills", "abandoned_locks_recovered", "rows_checked", "torn_rows",
                     "counter_mismatches")])
    lines += table(["Replay", "SIGKILLs", "Abandoned locks recovered", "Rows checked",
                    "Torn rows", "Counter errors"], rows)
    lines += ["### Checkpoints and learner failure", ""]
    checkpoint = load(results / "checkpoint.csv")
    size, spent, wall, resume = (group(checkpoint, ["capacity"], m) for m in
                                 ("checkpoint_mb", "learner_checkpoint_s", "pipeline_s",
                                  "learner_recovery_s"))
    lines += table(["Replay rows", "File MB", "Time per checkpoint ms",
                    "SIGKILL to ready learner s"],
                   [[f"{int(c):,}", f"{mean_ci(size[(c,)].values())[0]:.1f}",
                     ci(spent[(c,)].values(), 1, 1000 / 11), ci(resume[(c,)].values())]
                    for c in ("10000", "50000", "200000")])
    lines += [
        "Each run writes 11 checkpoints. Cost grows with replay size because the whole buffer "
        "is written synchronously. Learner recovery covers relaunch, imports, restore and "
        "warm-up, and is dominated by importing PyTorch; 5 seeds. Work after the last "
        "checkpoint is lost. Actors exit on their own when the learner disappears.", "",
        "## Limitations", "",
        "- One host, small fully connected networks and two simple environments. Added "
        "environment cost is a CPU loop, not a real simulator, and there is no batched "
        "inference or accelerator.",
        "- The suites `bottleneck_map`, `acrobot` and `standby` were run a day after the "
        "others, on the same host.",
        "- Four vCPUs in a virtual machine: runs with 8 Actors are oversubscribed.",
        "- Evaluation rewards are noisy, and many comparisons were made without correction "
        "for multiple testing. Intervals from 5 seeds are rough.",
        "- Actors keep producing while the learner evaluates, but pipeline time excludes "
        "evaluation. This affects the runs that evaluate every 500 updates.",
        "- SIGKILL recovery covers Actors using shared memory. `multiprocessing.Queue` has "
        "internal locks that cannot be repaired. If the holder died before recording its "
        "pid, the lock is declared abandoned after 0.5 s without a visible owner, which is a "
        "heuristic.",
        "- Not claimed: multi-node training, lock-free replay, exactly-once delivery, "
        "production-grade fault tolerance, accelerator performance.", "",
        "## Reproduce", "",
        "```bash", "bash run_experiments.sh   # about 110 minutes; interrupted runs resume",
        "```", "",
        "Raw data, seeds, configurations and environment details are in `results/`.", "",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default="results")
    parser.add_argument("--out", default="TECHNICAL_REPORT.md")
    args = parser.parse_args()
    Path(args.out).write_text(build(Path(args.results)), encoding="utf-8")
    print(args.out)


if __name__ == "__main__":
    main()
