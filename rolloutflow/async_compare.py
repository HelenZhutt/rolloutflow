"""Reproducible fixed-budget asynchronous training and failure matrix."""
import argparse
import csv
import os
import subprocess
import sys
from pathlib import Path


def _last_row(path):
    with open(path) as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise RuntimeError(f"training produced no evaluations: {path}")
    return rows[-1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--modes", nargs="+", default=["shared", "sharded"])
    parser.add_argument("--flow-controls", nargs="+", choices=["none", "adaptive"],
                        default=["none", "adaptive"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--actors", type=int, default=4)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--env-steps", type=int, default=10000)
    parser.add_argument("--capacity", type=int, default=10000)
    parser.add_argument("--failure-step", type=int, default=0)
    parser.add_argument("--max-policy-lag", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out-dir", default="results/async_controlled")
    parser.add_argument("--out", default="results/async_controlled_summary.csv")
    args = parser.parse_args()
    if min(args.actors, args.steps, args.env_steps, args.capacity) <= 0:
        parser.error("budgets must be positive")
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    summary = []
    for seed in args.seeds:
        for mode in args.modes:
            for flow in args.flow_controls:
                label = f"{mode}_{flow}_lag{args.max_policy_lag}_seed{seed}"
                output = str(Path(args.out_dir) / f"{label}.csv")
                command = [
                    sys.executable, "-m", "rolloutflow.train", "--mode", mode,
                    "--flow-control", flow, "--actors", str(args.actors),
                    "--steps", str(args.steps), "--env-steps", str(args.env_steps),
                    "--capacity", str(args.capacity), "--seed", str(seed),
                    "--device", args.device, "--eval-every", str(args.steps),
                    "--out", output,
                ]
                if args.failure_step:
                    command += ["--inject-failure-step", str(args.failure_step),
                                "--max-actor-restarts", "1"]
                if args.max_policy_lag:
                    command += ["--max-policy-lag", str(args.max_policy_lag)]
                subprocess.run(command, check=True)
                row = _last_row(output)
                row["run"] = label
                row["fixed_env_budget"] = args.env_steps
                row["injected_failure_step"] = args.failure_step
                row["max_policy_lag_config"] = args.max_policy_lag
                summary.append(row)
    fields = ["run", "fixed_env_budget", "injected_failure_step",
              "max_policy_lag_config"] + [
        key for key in summary[0] if key not in
        {"run", "fixed_env_budget", "injected_failure_step", "max_policy_lag_config"}]
    with open(args.out, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields,lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)
    print(f"wrote {len(summary)} controlled runs to {args.out}")


if __name__ == "__main__":
    main()
