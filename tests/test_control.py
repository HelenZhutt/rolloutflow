import multiprocessing as mp
import time

import numpy as np

from rolloutflow.control import FlowPolicy, pacing_delay, sample_fresh
from rolloutflow.replay import ReplayRing


def test_pacing_reacts_to_backlog_fill_and_lag():
    policy = FlowPolicy(target_replay_ratio=1, high_watermark=.8,
                        max_policy_lag=100, max_delay_ms=10)
    assert pacing_delay(policy, 100, 100, 100, 1000, 0) == 0
    assert pacing_delay(policy, 900, 100, 900, 1000, 0) > 0
    assert pacing_delay(policy, 100, 100, 100, 1000, 200) == .01


def test_freshness_sampling_prefers_recent_policy():
    ring = ReplayRing(mp.get_context("spawn"), 100, 5)
    rows = np.zeros((100, 5))
    rows[:, 0] = time.monotonic()
    rows[:50, 3] = 1
    rows[50:, 3] = 10
    ring.insert(rows)
    batch, fraction = sample_fresh(ring, 16, np.random.default_rng(2), 10, 2)
    assert np.all(batch[:, 3] >= 8)
    assert fraction == 1
