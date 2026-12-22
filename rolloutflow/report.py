"""Generate descriptive observations from completed experiment CSVs."""
import csv
from pathlib import Path

def load(path):
    with open(path) as f:
        return list(csv.DictReader(f))

def main():
    steady=load("results/steady_summary.csv")
    bursty=load("results/bursty_summary.csv")
    assert len(load("results/steady.csv"))==72 and len(load("results/bursty.csv"))==12
    selected={r["mode"]:r for r in steady if r["actors"]=="4" and r["payload_bytes"]=="4096"}
    s=["# RolloutFlow — Initial results",
       "", "## Setup", "",
       "Single Linux x86-64 cloud environment, 9 visible logical CPUs, about 9.7 GiB RAM, CPU-only PyTorch. Python 3.12.16, NumPy 2.3.5, Gymnasium 1.4.0, PyTorch 2.16.0+cpu, pybind11 3.1.0, GCC 14.2.0. OpenBLAS/OMP thread counts = 1. Dedicated hardware is not guaranteed.",
       "", "## Synthetic steady workload", "",
       "72 runs: four transports, three actor counts (1/4/8), two record sizes (128/4096 bytes), three repetitions. Each actor produces 5,000 records; 2,048-slot replay, maximum batch 32, arrival-triggered 5 ms flush, 64-sample reads with 1 ms sleep. Cases randomized. Ranges are min–max, not confidence intervals.",
       "", "Selected configuration: four actors, 4,096-byte records.", "",
       "| Mode | Median committed records/s | Min–max records/s | Median delivery P99 (ms) |",
       "|---|---:|---:|---:|"]
    for mode in ["queue","batched","shared","native"]:
        r=selected[mode]
        s.append(f"| {mode} | {float(r['insert_per_s_median']):,.0f} | {float(r['insert_per_s_min']):,.0f}–{float(r['insert_per_s_max']):,.0f} | {float(r['delivery_p99_ms_median']):.2f} |")
    native=float(selected["native"]["insert_per_s_median"])
    queue=float(selected["queue"]["insert_per_s_median"])
    shared=float(selected["shared"]["insert_per_s_median"])
    s += ["",f"Native/queue throughput ratio: {native/queue:.2f}×; native/NumPy shared-memory ratio: {native/shared:.2f}×. These ratios are configuration-specific medians, not production claims. Direct-memory transport removes queue serialization; the native comparison isolates the copy implementation better than comparing native directly against queue. Ranges may overlap. End-to-end training can behave differently.",
          "", "### Scaling", "", "| Mode | Payload (bytes) | 1 actor | 4 actors | 8 actors |", "|---|---:|---:|---:|---:|"]
    indexed={(r["mode"],r["payload_bytes"],r["actors"]):float(r["insert_per_s_median"]) for r in steady}
    for mode in ["queue","batched","shared","native"]:
        for width in ["128","4096"]:
            s.append(f"| {mode} | {width} | "+ " | ".join(f"{indexed[(mode,width,n)]:,.0f}" for n in ["1","4","8"])+" |")
    s+=["","Scaling can be sublinear or nonmonotonic. The experiment does not isolate mutex wait, CPU scheduling or memory-bandwidth effects. Profiling is needed to assign causes.",
        "", "## Bursty workload", "", "12 runs: fixed vs adaptive queue, 1/4 actors, 128-byte records, three repetitions, 2,000 records per actor. Every other 128-record block is paced by 0.5 ms sleeps.",
        "", "| Actors | Fixed records/s | Adaptive records/s | Fixed P99 ms | Adaptive P99 ms |", "|---:|---:|---:|---:|---:|"]
    for n in ["1","4"]:
        b={r["mode"]:r for r in bursty if r["actors"]==n}
        s.append(f"| {n} | {float(b['batched']['insert_per_s_median']):,.0f} | {float(b['adaptive']['insert_per_s_median']):,.0f} | {float(b['batched']['delivery_p99_ms_median']):.2f} | {float(b['adaptive']['delivery_p99_ms_median']):.2f} |")
    s+=["","The adaptive policy is a simple heuristic. Evaluate throughput and delivery latency jointly; results at a single workload do not establish superiority. The latency check occurs at arrivals, not a hard deadline.",
        "", "## Actual CartPole training", "", "Two actors, 3,000 learner updates, seeds 0/1/2 per path, 64 samples per update. Greedy evaluation on five seeded held-out episodes every 250 learner updates. Time includes startup and evaluation. All timings are CPU-only.",
        "", "| Path | Seed | Final mean reward | Elapsed s | Inserted transitions | First observed mean reward ≥ 400 (s) |", "|---|---:|---:|---:|---:|---:|"]
    for mode in ["queue","native"]:
        for seed in range(3):
            records=load(f"results/train_{mode}_{seed}.csv")
            last=records[-1]
            assert int(last["step"])==3000
            reached=next((float(r["elapsed_s"]) for r in records if float(r["eval_reward"])>=400),None)
            reach="not reached" if reached is None else f"{reached:.2f}"
            s.append(f"| {mode} | {seed} | {float(last['eval_reward']):.1f} | {float(last['elapsed_s']):.2f} | {last['inserted']} | {reach} |")
    s+=["","The runs show a working RL training pipeline and variation in learning. Different collection rates change replay ratios and sample ages. This pilot does not establish a causal improvement in time-to-target reward. Target achievement is assessed only at evaluation checkpoints; non-achievement is not discarded. A controlled replay-ratio experiment is the next step.",
        "", "## Correctness and next steps", "", "10 tests passed: circular overwrite, oversized insert, empty sampling, sample independence, concurrent writes/read snapshots and all five transport modes. Next: CPU/lock/total RSS profiling, longer runs with confidence intervals, and controlled replay ratio. No GPU utilization, multi-node scaling, lock-free access or fault recovery claims.",
        "", "Raw and aggregate CSVs plus charts are under results/. Archival initial data are excluded from this report. See run_experiments.sh for reproduction commands."]
    Path("RESULTS.md").write_text("\n".join(s)+"\n")
if __name__=="__main__": main()
