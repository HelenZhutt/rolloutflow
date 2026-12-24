"""Figures for the technical report, drawn only from the raw CSV files."""
import argparse
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from .stats import group, load, mean_ci, paired_ratio  # noqa: E402

BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"
INK, MUTED, GRID, IDLE = "#1f1f1f", "#6b6b6b", "#e6e6e6", "#d4d4d4"
SEQUENTIAL = LinearSegmentedColormap.from_list("blue", ["#f4f8fd", "#84b9f3", "#1757ac"])
DIVERGING = LinearSegmentedColormap.from_list("ratio", [ORANGE, "#f2f2f2", BLUE])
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
            "Benchmark A: Actors sleep 0.2 ms per step",
            "Benchmark B: same budget, no sleep")):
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


def recovery_curves(results, suite, keys, edges):
    """configuration -> runs x bins, commit rate relative to the pre-fault mean."""
    traces = defaultdict(list)
    for row in load(results / f"{suite}_trace.csv"):
        traces[row["case"]].append((float(row["t_s"]), int(row["committed"])))
    curves = defaultdict(list)
    for run in load(results / f"{suite}.csv"):
        trace = np.array(traces[run["case"]])
        rate = np.diff(np.interp(edges, trace[:, 0], trace[:, 1])) / np.diff(edges)
        before = rate[edges[1:] <= 1e-9].mean()
        curves[tuple(run[k] for k in keys)].append(rate / before)
    return {key: np.array(value) for key, value in curves.items()}


def recovery(results, out):
    edges = np.round(np.arange(-0.2, 0.301, 0.02), 3)
    curves = recovery_curves(results, "standby", ["standby"], edges)
    fig, axis = plt.subplots(figsize=(7.5, 3.9))
    for key, label, color, marker in (("0", "Cold start", BLUE, "o"),
                                      ("1", "Warm standby", AQUA, "D")):
        stats = np.array([mean_ci(column) for column in curves[(key,)].T]) * 100
        centers = 1000 * (edges[:-1] + edges[1:]) / 2
        axis.fill_between(centers, stats[:, 1], stats[:, 2], color=color, alpha=0.15,
                          linewidth=0)
        axis.plot(centers, stats[:, 0], color=color, linewidth=2, marker=marker,
                  markersize=6, markeredgecolor="white", label=label)
    axis.axvline(0, color=INK, linewidth=1)
    axis.text(4, 118, "SIGKILL", color=INK, fontsize=9)
    axis.set_ylim(0, 130)
    axis.set_xlabel("Time since SIGKILL of 1 of 4 Actors (ms), 20 ms bins", color=MUTED)
    axis.set_ylabel("Commit rate, % of pre-fault", color=MUTED)
    axis.set_title("A warm standby shortens the throughput dip\nmean and 95% CI, 10 seeds",
                   loc="left", color=INK, fontsize=11)
    axis.legend(frameon=False, loc="lower right")
    _style(axis)
    _save(fig, out, "recovery.png")


MAP_LEARNERS = (("64", "64", "4.6k params\nbatch 64"),
                ("64", "1024", "4.6k params\nbatch 1,024"),
                ("256", "64", "67.6k params\nbatch 64"),
                ("1024", "64", "1.06M params\nbatch 64"))
MAP_WORK = ("0", "1500", "5000", "15000", "50000")


def bottleneck_map(results, out):
    rows = load(results / "bottleneck_map.csv")
    keys = ["hidden", "learner_batch", "env_work", "mode", "parameter_layout"]
    pipeline = group(rows, keys, "pipeline_s")
    idle = group(rows, keys, "learner_drain_s")
    base = ("sharded", "per_tensor")

    def cells(value):
        return np.array([[value((h, b, w)) for w in MAP_WORK] for h, b, _ in MAP_LEARNERS])

    def speedup(system):
        return cells(lambda c: paired_ratio(pipeline[(*c, *base)],
                                            pipeline[(*c, *system)])[0])

    panels = (("Learner idle, % of pipeline time",
               cells(lambda c: 100 * np.mean(list(idle[(*c, *base)].values()))
                     / np.mean(list(pipeline[(*c, *base)].values()))),
               "{:.0f}", SEQUENTIAL, (0, 100)),
              ("Speedup from C++ sampling", speedup(("native_sharded", "per_tensor")),
               "{:.2f}", DIVERGING, (0.5, 1.5)),
              ("Speedup from flat parameters", speedup(("sharded", "flat")),
               "{:.2f}", DIVERGING, (0.5, 1.5)))
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), sharey=True)
    for axis, (title, values, form, colors, limits) in zip(axes, panels):
        axis.imshow(values, cmap=colors, vmin=limits[0], vmax=limits[1], aspect="auto")
        for y, x in np.ndindex(values.shape):
            dark = colors is SEQUENTIAL and values[y, x] > 55
            axis.text(x, y, form.format(values[y, x]), ha="center", va="center",
                      color="white" if dark else INK, fontsize=10)
        axis.set_xticks(range(5), [_duration(np.median([
            float(r["actor_env_us"]) for r in rows if r["env_work"] == w]))
            for w in MAP_WORK])
        axis.set_yticks(range(4), [label for _, _, label in MAP_LEARNERS])
        axis.set_xticks(np.arange(-0.5, 5), minor=True)
        axis.set_yticks(np.arange(-0.5, 4), minor=True)
        axis.grid(which="minor", color="white", linewidth=2)
        axis.tick_params(which="both", length=0, colors=MUTED)
        axis.spines[:].set_visible(False)
        axis.set_title(title, loc="left", color=INK, fontsize=11)
        axis.set_xlabel("CPU time per environment step", color=MUTED)
    fig.tight_layout()
    _save(fig, out, "bottleneck_map.png")


def _duration(us):
    return f"{us:.0f} µs" if us < 950 else f"{us / 1000:.0f} ms"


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
    parser.add_argument("--results", default="results")
    args = parser.parse_args()
    results = Path(args.results)
    for draw in (critical_path, bottleneck_map, learner_batch, scaling, recovery, contention):
        draw(results, results)


if __name__ == "__main__":
    main()
