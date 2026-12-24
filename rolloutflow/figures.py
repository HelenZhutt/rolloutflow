"""Figures for the v0.6 report, drawn only from the raw CSV files."""
import argparse
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .stats import group, load, mean_ci  # noqa: E402

BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"
INK, MUTED, GRID, IDLE = "#1f1f1f", "#6b6b6b", "#e6e6e6", "#d4d4d4"
MODES = {"shared": ("Global lock", BLUE, "o"),
         "sharded": ("Python shards", ORANGE, "s"),
         "native_sharded": ("C++ shards", AQUA, "D"),
         "batched": ("Queue, batched", VIOLET, "^"),
         "queue": ("Queue, 1 row/message", ORANGE, "s")}


def _style(axis, grid="y"):
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color(GRID)
    axis.tick_params(colors=MUTED, length=0)
    axis.grid(axis=grid, color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)


def _save(fig, out, name):
    fig.savefig(out / name, dpi=170, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def _lines(axis, groups, modes, xs, scale=1.0):
    for mode in modes:
        label, color, marker = MODES[mode]
        stats = np.array([mean_ci(groups[(mode, str(x))].values()) for x in xs]) * scale
        axis.errorbar(range(len(xs)), stats[:, 0],
                      yerr=[stats[:, 0] - stats[:, 1], stats[:, 2] - stats[:, 0]],
                      color=color, marker=marker, markersize=7, linewidth=2, capsize=3,
                      markeredgecolor="white", label=label)
    axis.set_xticks(range(len(xs)), xs)


def critical_path(results, out):
    rows = load(results / "strict.csv")
    configs = [("sharded", "per_tensor", "Python shards, 6-tensor Adam"),
               ("native_sharded", "per_tensor", "C++ shards, 6-tensor Adam"),
               ("native_sharded", "flat", "C++ shards, flat Adam")]
    parts = [("Replay sampling", ("sample",), ORANGE),
             ("Forward, backward, tensors", ("convert", "forward", "backward"), BLUE),
             ("Clip + Adam", ("optimizer",), AQUA),
             ("Idle, waiting for Actors", ("drain",), IDLE)]
    fig, axes = plt.subplots(2, 1, figsize=(9, 4.6), sharex=True)
    for axis, delay, title in zip(axes, ("0.2", "0.0"), (
            "v0.5 setting: Actors sleep 0.2 ms per step",
            "Same budget, no Actor sleep")):
        for y, (mode, layout, _) in enumerate(configs):
            chosen = [r for r in rows if (r["actor_delay_ms"], r["mode"],
                                          r["parameter_layout"]) == (delay, mode, layout)]
            left = 0
            for label, phases, color in parts:
                value = 1000 * np.mean([sum(float(r[f"learner_{p}_s"]) for p in phases)
                                        for r in chosen])
                axis.barh(y, value, left=left, height=0.55, color=color,
                          edgecolor="white", linewidth=1.5, label=label if y == 0 else None)
                left += value
            total = 1000 * np.mean([float(r["pipeline_s"]) for r in chosen])
            axis.text(max(left, total) + 12, y, f"{total:.0f} ms", va="center", color=INK)
        axis.set_yticks(range(3), [c[2] for c in configs])
        axis.invert_yaxis()
        axis.set_title(title, loc="left", color=INK, fontsize=11)
        _style(axis, "x")
    axes[1].set_xlabel("Learner wall time after warm-up (ms); label = pipeline time",
                       color=MUTED)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    _save(fig, out, "critical_path.png")


def learner_batch(results, out):
    groups = group(load(results / "learner_batch.csv"), ["mode", "learner_batch"],
                   "pipeline_s")
    fig, axis = plt.subplots(figsize=(7, 4))
    _lines(axis, groups, ("sharded", "native_sharded", "shared"), (64, 256, 1024))
    axis.set_ylim(0)
    axis.set_xlabel("Learner batch size", color=MUTED)
    axis.set_ylabel("Pipeline time (s)", color=MUTED)
    axis.set_title("Sampler speed matters end to end only at large batches\n"
                   "10k environment steps, 1k updates; mean and 95% CI, 5 seeds",
                   loc="left", color=INK, fontsize=11)
    axis.legend(frameon=False)
    _style(axis)
    _save(fig, out, "learner_batch.png")


def scaling(results, out):
    rows = load(results / "scaling.csv")
    modes = ("shared", "native_sharded", "batched", "queue")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    _lines(axes[0], group(rows, ["mode", "actors"], "env_steps_per_s"), modes,
           (1, 2, 4, 8), 1e-3)
    _lines(axes[1], group(rows, ["mode", "actors"], "updates_per_s"), modes, (1, 2, 4, 8))
    axes[0].set_ylim(0)
    axes[1].set_yscale("log")
    axes[0].set_title("Environment steps (thousands/s)", loc="left", color=INK, fontsize=11)
    axes[1].set_title("Learner updates per second (log scale)", loc="left", color=INK,
                      fontsize=11)
    for axis in axes:
        axis.set_xlabel("Actors on 4 vCPUs", color=MUTED)
        _style(axis)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout()
    _save(fig, out, "scaling.png")


def recovery_curves(results, edges):
    """(mode, kind) -> runs x bins, commit rate relative to the pre-fault mean."""
    traces = defaultdict(list)
    for row in load(results / "faults_trace.csv"):
        traces[row["case"]].append((float(row["t_s"]), int(row["committed"])))
    curves = defaultdict(list)
    for run in load(results / "faults.csv"):
        trace = np.array(traces[run["case"]])
        rate = np.diff(np.interp(edges, trace[:, 0], trace[:, 1])) / np.diff(edges)
        before = rate[edges[1:] <= 1e-9].mean()
        curves[(run["mode"], run["failure_kind"])].append(rate / before)
    return {key: np.array(value) for key, value in curves.items()}


def recovery(results, out):
    edges = np.round(np.arange(-0.3, 0.501, 0.05), 3)
    curves = recovery_curves(results, edges)
    fig, axis = plt.subplots(figsize=(7.5, 3.9))
    for mode in ("shared", "native_sharded"):
        label, color, marker = MODES[mode]
        stats = np.array([mean_ci(column) for column in curves[(mode, "sigkill")].T])
        centers = 1000 * (edges[:-1] + edges[1:]) / 2
        axis.fill_between(centers, stats[:, 1] * 100, stats[:, 2] * 100, color=color,
                          alpha=0.15, linewidth=0)
        axis.plot(centers, stats[:, 0] * 100, color=color, linewidth=2, marker=marker,
                  markersize=6, markeredgecolor="white", label=label)
    axis.axvline(0, color=INK, linewidth=1)
    axis.text(6, 116, "SIGKILL", color=INK, fontsize=9)
    axis.set_ylim(0, 125)
    axis.set_xlabel("Time since SIGKILL of 1 of 4 Actors (ms), 50 ms bins", color=MUTED)
    axis.set_ylabel("Commit rate, % of pre-fault", color=MUTED)
    axis.set_title("Throughput recovers in about 100 ms\nmean and 95% CI, 10 seeds",
                   loc="left", color=INK, fontsize=11)
    axis.legend(frameon=False, loc="lower right")
    _style(axis)
    _save(fig, out, "recovery.png")


def contention(results, out):
    rows = load(results / "contention.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9))
    for name, color, marker, label in (("global", BLUE, "o", "Global lock"),
                                       ("sharded", ORANGE, "s", "One lock per Actor")):
        for axis, metric, scale in ((axes[0], "records_per_s", 1e-3),
                                    (axes[1], "wait_wall_ratio", 1)):
            groups = group(rows, ["architecture", "actors"], metric)
            stats = scale * np.array([mean_ci(groups[(name, str(a))].values())
                                      for a in (1, 2, 4, 8)])
            axis.errorbar(range(4), stats[:, 0],
                          yerr=[stats[:, 0] - stats[:, 1], stats[:, 2] - stats[:, 0]],
                          color=color, marker=marker, markersize=7, linewidth=2,
                          capsize=3, markeredgecolor="white", label=label)
            axis.set_xticks(range(4), (1, 2, 4, 8))
            axis.set_xlabel("Writers on 4 vCPUs", color=MUTED)
            _style(axis)
    for axis in axes:
        axis.set_ylim(0)
    axes[0].set_title("Committed 4 KiB records (thousands/s)", loc="left", color=INK,
                      fontsize=11)
    axes[1].set_title("Cumulative lock wait / wall time", loc="left", color=INK, fontsize=11)
    axes[0].legend(frameon=False, loc="lower right")
    fig.tight_layout()
    _save(fig, out, "contention.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default="results/v06")
    args = parser.parse_args()
    results = Path(args.results)
    for draw in (critical_path, learner_batch, scaling, recovery, contention):
        draw(results, results)


if __name__ == "__main__":
    main()
