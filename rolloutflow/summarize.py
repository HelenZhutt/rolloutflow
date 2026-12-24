"""Aggregate repetitions without assuming a performance improvement."""
import argparse
import csv
from collections import defaultdict
import numpy as np

def main():
    p=argparse.ArgumentParser()
    p.add_argument("input")
    p.add_argument("--out",required=True)
    a=p.parse_args()
    groups=defaultdict(list)
    with open(a.input) as f:
        for row in csv.DictReader(f):
            groups[(row["mode"],int(row["actors"]),int(row["payload_bytes"]),row["workload"])].append(row)
    candidates=["insert_per_s","delivery_p99_ms","sample_p99_ms","sampled_per_s",
                "lock_wait_ms","lock_hold_ms","copy_ms","cpu_cores_used","peak_rss_mb"]
    metrics=[metric for metric in candidates
             if all(metric in row for rows in groups.values() for row in rows)]
    with open(a.out,"w",newline="") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow(["mode","actors","payload_bytes","workload","runs"]+
                        [m+"_"+stat for m in metrics for stat in ("median","min","max")])
        for (mode,actors,bytes_,workload),rows in sorted(groups.items()):
            out=[mode,actors,bytes_,workload,len(rows)]
            for m in metrics:
                vals=np.array([float(r[m]) for r in rows])
                vals=vals[np.isfinite(vals)]
                out.extend([np.median(vals),min(vals),max(vals)] if len(vals) else [float("nan")]*3)
            writer.writerow(out)
if __name__=="__main__": main()
