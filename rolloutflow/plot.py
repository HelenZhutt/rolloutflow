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
    styles={"queue":"#777777","batched":"#d18b39","shared":"#2a8f79","native":"#396cba","adaptive":"#9254aa"}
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

def main():
    p=argparse.ArgumentParser()
    p.add_argument("kind",choices=["benchmark","training"])
    p.add_argument("source")
    p.add_argument("out")
    a=p.parse_args()
    if a.kind=="benchmark": benchmark(a.source,a.out)
    else: training(a.source,a.out)

if __name__=="__main__": main()
