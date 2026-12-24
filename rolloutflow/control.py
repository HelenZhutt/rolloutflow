"""Adaptive actor pacing and freshness-aware replay sampling."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FlowPolicy:
    target_replay_ratio: float = 1.0
    high_watermark: float = 0.8
    max_policy_lag: int = 200
    max_delay_ms: float = 5.0

    def __post_init__(self):
        if self.target_replay_ratio <= 0:
            raise ValueError("target replay ratio must be positive")
        if not 0 < self.high_watermark <= 1:
            raise ValueError("high watermark must be in (0, 1]")
        if self.max_policy_lag <= 0 or self.max_delay_ms < 0:
            raise ValueError("invalid lag or delay")


def pacing_delay(policy, inserted, sampled, occupancy, capacity, policy_lag):
    """Return an actor-side delay that reacts to backlog, fill and policy lag."""
    if capacity <= 0:
        raise ValueError("capacity must be positive")
    desired_inserted = sampled / policy.target_replay_ratio
    backlog_pressure = max(0.0, inserted - desired_inserted) / capacity
    fill = occupancy / capacity
    fill_pressure = max(0.0, fill - policy.high_watermark) / policy.high_watermark
    lag_pressure = max(0.0, policy_lag - policy.max_policy_lag) / policy.max_policy_lag
    pressure = min(1.0, max(backlog_pressure, fill_pressure, lag_pressure))
    return pressure * policy.max_delay_ms / 1000.0


def sample_fresh(replay, batch_size, rng, current_version, max_policy_lag,
                 version_column=-2, oversample=4):
    """Prefer recent-policy rows while always returning a complete batch.

    If too few eligible rows exist, the newest candidates fill the remainder.
    This bounded fallback prevents learner stalls and makes the trade-off visible
    through the returned eligible fraction.
    """
    if batch_size <= 0 or oversample < 1 or max_policy_lag < 0:
        raise ValueError("invalid freshness sampling configuration")
    candidates = replay.sample(batch_size * oversample, rng)
    versions = candidates[:, version_column]
    eligible = np.flatnonzero(versions >= current_version - max_policy_lag)
    if len(eligible) >= batch_size:
        selected = rng.choice(eligible, size=batch_size, replace=False)
        return candidates[selected], 1.0
    chosen = list(eligible)
    remaining = np.setdiff1d(np.arange(len(candidates)), eligible, assume_unique=True)
    order = remaining[np.argsort(versions[remaining])[::-1]]
    chosen.extend(order[:batch_size - len(chosen)])
    return candidates[np.asarray(chosen, dtype=np.int64)], len(eligible) / batch_size
