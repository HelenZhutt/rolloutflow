"""Bootstrap summaries shared by the report and the figures."""
import csv
from collections import defaultdict

import numpy as np

RESAMPLES = 10000


def load(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def group(rows, keys, metric):
    """{key values: {seed: metric}}"""
    groups = defaultdict(dict)
    for row in rows:
        seed = row.get("seed", row.get("repeat"))
        groups[tuple(row[key] for key in keys)][seed] = float(row[metric])
    return dict(groups)


def mean_ci(values, seed=0):
    """Mean with a 95% percentile-bootstrap interval over independent runs."""
    values = np.asarray(list(values), dtype=float)
    draws = np.random.default_rng(seed).integers(0, len(values), (RESAMPLES, len(values)))
    low, high = np.percentile(values[draws].mean(axis=1), [2.5, 97.5])
    return float(values.mean()), float(low), float(high)


def paired_ratio(numerator, denominator, seed=0):
    """Ratio of means; runs are resampled in pairs that share a seed block."""
    shared = sorted(set(numerator) & set(denominator))
    if not shared:
        raise ValueError("no paired runs")
    a = np.array([numerator[s] for s in shared])
    b = np.array([denominator[s] for s in shared])
    draws = np.random.default_rng(seed).integers(0, len(a), (RESAMPLES, len(a)))
    ratios = a[draws].mean(axis=1) / b[draws].mean(axis=1)
    low, high = np.percentile(ratios, [2.5, 97.5])
    return float(a.mean() / b.mean()), float(low), float(high)
