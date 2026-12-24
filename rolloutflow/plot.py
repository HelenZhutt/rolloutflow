"""Plot measured data only. No estimated or interpolated measurements."""
import argparse
import csv
import glob
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

def benchmark(path,out):
    groups=defaultdict(list)
    for r in csv.DictReader(open(path)):
        groups[(int(r["payload_bytes"]),r["mode"],int(r["actors"]))].append(r)
    widths=sorted({key[0] for key in groups})
    fig,axs=plt.subplots(2,len(widths),figsize=(5.5*len(widths),7),squeeze=False)
    styles={"queue":"#777777","batched":"#d18b39","shared":"#2a8f79",
            "native":"#396cba","adaptive":"#9254aa","sharded":"#d1495b",
            "native_sharded":"#6b4c9a","per_actor":"#4f772d"}
    for col,width in enumerate(widths):
        for mode in sorted({key[1] for key in groups if key[0]==width}):
            actors=sorted({key[2] for key in groups if key[:2]==(width,mode)})
            for row,metric in enumerate(["insert_per_s","delivery_p99_ms"]):
                vals=[np.array([float(r[metric]) for r in groups[(width,mode,n)]]) for n in actors]
                scale=1000 if row==0 else 1
                med=np.array([np.median(v) for v in vals])/scale
                lo=np.array([min(v) for v in vals])/scale
                hi=np.array([max(v) for v in vals])/scale
                axs[row,col].errorbar(actors,med,yerr=[med-lo,hi-med],label=mode,marker="o",
                                      capsize=3,color=styles.get(mode))
                axs[row,col].set_xticks(actors)
                axs[row,col].set_xlabel("Actors")
                axs[row,col].grid(alpha=.25)
        axs[0,col].set_title(f"{width:,} byte records")
        axs[0,col].set_ylabel("Committed records (thousands/s)")
        axs[1,col].set_ylabel("Delivery P99 (ms)")
        axs[1,col].set_yscale("log")
    axs[0,0].legend(frameon=False)
    fig.suptitle("Replay transport: median and min–max across runs")
    fig.tight_layout()
    fig.savefig(out,dpi=160)
    plt.close(fig)

def training(pattern,out):
    runs=defaultdict(list)
    for path in sorted(glob.glob(pattern)):
        rows=list(csv.DictReader(open(path)))
        if rows: runs[rows[0]["mode"]].append(rows)
    fig,ax=plt.subplots(figsize=(8,4.5))
    for mode,series in runs.items():
        for i,rows in enumerate(series):
            ax.plot([float(r["elapsed_s"]) for r in rows],[float(r["eval_reward"]) for r in rows],
                    alpha=.75,marker=".",label=mode+" seed "+rows[0]["seed"])
    ax.set_xlabel("Elapsed seconds (startup + evaluation included)")
    ax.set_ylabel("Mean reward (5 evaluation episodes)")
    ax.set_title("CartPole training: individual runs, not causal speedup")
    ax.grid(alpha=.25)
    ax.legend(ncol=2,fontsize=8,frameon=False)
    fig.tight_layout()
    fig.savefig(out,dpi=160)
    plt.close(fig)

def _rows(path):
    with open(path) as handle:
        return list(csv.DictReader(handle))

def _median_groups(rows, keys, metrics):
    groups=defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    return {key:{metric:np.median([float(row[metric]) for row in values])
                 for metric in metrics}
            for key,values in groups.items()}

def contention(path,out):
    rows=_rows(path)
    grouped=_median_groups(rows,["architecture","actors"],
                           ["records_per_s","wait_wall_ratio"])
    actors=sorted({int(row["actors"]) for row in rows})
    architectures=sorted({row["architecture"] for row in rows})
    colors={"global":"#64748b","sharded":"#d1495b"}
    fig,axes=plt.subplots(1,2,figsize=(10,4.2))
    width=.34
    x=np.arange(len(actors))
    for offset,architecture in enumerate(architectures):
        shift=(offset-(len(architectures)-1)/2)*width
        throughput=[grouped[(architecture,str(actor))]["records_per_s"]/1000
                    for actor in actors]
        wait=[grouped[(architecture,str(actor))]["wait_wall_ratio"] for actor in actors]
        axes[0].bar(x+shift,throughput,width,label=architecture,
                    color=colors.get(architecture))
        axes[1].bar(x+shift,wait,width,label=architecture,
                    color=colors.get(architecture))
    for axis in axes:
        axis.set_xticks(x,actors)
        axis.set_xlabel("Actors")
        axis.grid(axis="y",alpha=.25)
    axes[0].set_ylabel("Committed records (thousands/s)")
    axes[0].set_title("Fixed-work throughput")
    axes[1].set_ylabel("Cumulative lock wait / wall time")
    axes[1].set_title("Lock contention")
    axes[0].legend(frameon=False)
    fig.suptitle("Global versus sharded replay (median of 5 runs)")
    fig.tight_layout()
    fig.savefig(out,dpi=180)
    plt.close(fig)

def asynchronous(path,out):
    rows=_rows(path)
    metrics=[("elapsed_s","Elapsed time (s)"),("eval_reward","Evaluation reward"),
             ("sample_time_ms","Cumulative sample time (ms)"),
             ("mean_sample_age_ms","Mean sample age (ms)")]
    grouped=_median_groups(rows,["mode","flow_control"],[metric for metric,_ in metrics])
    names={"native_sharded":"C++ shards","sharded":"Python shards","shared":"Global"}
    modes=[mode for mode in ("shared","sharded","native_sharded")
           if any(key[0]==mode for key in grouped)]
    flows=[flow for flow in ("none","adaptive")
           if any(key[1]==flow for key in grouped)]
    colors={"none":"#2a8f79","adaptive":"#d18b39"}
    fig,axes=plt.subplots(2,2,figsize=(11,7.2))
    for axis,(metric,title) in zip(axes.flat,metrics):
        x=np.arange(len(modes))
        width=.34
        for index,flow in enumerate(flows):
            values=[grouped[(mode,flow)][metric] for mode in modes]
            shift=(index-(len(flows)-1)/2)*width
            axis.bar(x+shift,values,width,label=flow,color=colors[flow])
        axis.set_xticks(x,[names.get(mode,mode) for mode in modes])
        axis.set_title(title)
        axis.grid(axis="y",alpha=.25)
    axes[0,0].legend(frameon=False,title="Flow control")
    fig.suptitle("Strict asynchronous control: 10k environment steps, 1k updates\n"
                 "medians across 3 seeds")
    fig.tight_layout()
    fig.savefig(out,dpi=180)
    plt.close(fig)

def freshness(source,out):
    baseline_path,fresh_path=source.split(",",1)
    baseline=[row for row in _rows(baseline_path)
              if row["mode"]=="sharded" and row["flow_control"]=="adaptive"]
    fresh=_rows(fresh_path)
    series=[("Uniform",baseline,"#64748b"),("Freshness ≤ 200",fresh,"#9254aa")]
    metrics=[("policy_lag_p95","P95 policy lag"),
             ("mean_sample_age_ms","Mean sample age (ms)"),
             ("sample_time_ms","Cumulative sample time (ms)"),
             ("eval_reward","Evaluation reward")]
    fig,axes=plt.subplots(2,2,figsize=(9.5,7))
    for axis,(metric,title) in zip(axes.flat,metrics):
        for index,(label,rows,color) in enumerate(series):
            values=np.array([float(row[metric]) for row in rows])
            axis.bar(index,np.median(values),color=color,alpha=.85)
            axis.scatter(np.full(len(values),index)+np.linspace(-.07,.07,len(values)),
                         values,color="black",s=18,zorder=3)
        axis.set_xticks([0,1],[item[0] for item in series])
        axis.set_title(title)
        axis.grid(axis="y",alpha=.25)
    fig.suptitle("Freshness reduces lag but adds sampling cost\nindividual seeds over median bars")
    fig.tight_layout()
    fig.savefig(out,dpi=180)
    plt.close(fig)

def reliability(result_dir,out):
    fault=_rows(f"{result_dir}/fault_injection_summary.csv")
    device=[]
    for path in sorted(glob.glob(f"{result_dir}/device_*_summary.csv")):
        device.extend(_rows(path))
    fig,axes=plt.subplots(1,2,figsize=(10,4.2))
    recoveries=np.array([float(row["actor_recovery_ms"]) for row in fault])
    axes[0].bar([0], [np.median(recoveries)], color="#d1495b",width=.55)
    axes[0].scatter(np.linspace(-.06,.06,len(recoveries)),recoveries,
                    color="black",s=24,zorder=3)
    axes[0].set_xticks([0],["Actor restart"])
    axes[0].set_ylabel("Process restart call latency (ms)")
    axes[0].set_title("Fault injection: 3/3 recovered")
    devices=[row["device"] for row in device]
    elapsed=[float(row["elapsed_s"]) for row in device]
    axes[1].bar(devices,elapsed,color=["#396cba","#9254aa"][:len(devices)])
    axes[1].set_ylabel("Elapsed time (s)")
    axes[1].set_title("Tiny DQN device-path smoke test")
    for axis in axes:
        axis.grid(axis="y",alpha=.25)
    fig.suptitle("Recovery and hardware-path validation")
    fig.tight_layout()
    fig.savefig(out,dpi=180)
    plt.close(fig)

def native_sampling(path,out):
    rows=_rows(path)
    grouped=_median_groups(rows,["implementation","batch"],["samples_per_s"])
    batches=sorted({int(row["batch"]) for row in rows})
    implementations=[name for name in ("python","cpp_fused")
                     if any(key[0]==name for key in grouped)]
    labels={"python":"Python shards","cpp_fused":"C++ plan + gather"}
    colors={"python":"#64748b","cpp_fused":"#6b4c9a"}
    x=np.arange(len(batches))
    width=.34
    fig,axis=plt.subplots(figsize=(8.5,4.8))
    for index,name in enumerate(implementations):
        shift=(index-(len(implementations)-1)/2)*width
        values=[grouped[(name,str(batch))]["samples_per_s"]/1e6
                for batch in batches]
        bars=axis.bar(x+shift,values,width,label=labels[name],color=colors[name])
        axis.bar_label(bars,fmt="%.1f",padding=2,fontsize=8)
    axis.set_xticks(x,batches)
    axis.set_xlabel("Sample batch size")
    axis.set_ylabel("Rows sampled per second (millions)")
    axis.set_title("Occupancy-weighted sharded sampling\nmedian of 5 fixed-data runs")
    axis.grid(axis="y",alpha=.25)
    axis.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out,dpi=180)
    plt.close(fig)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("kind",choices=["benchmark","training","contention","async",
                                   "freshness","reliability","native_sampling"])
    p.add_argument("source")
    p.add_argument("out")
    a=p.parse_args()
    if a.kind=="benchmark": benchmark(a.source,a.out)
    elif a.kind=="training": training(a.source,a.out)
    elif a.kind=="contention": contention(a.source,a.out)
    elif a.kind=="async": asynchronous(a.source,a.out)
    elif a.kind=="freshness": freshness(a.source,a.out)
    elif a.kind=="reliability": reliability(a.source,a.out)
    else: native_sampling(a.source,a.out)

if __name__=="__main__": main()
