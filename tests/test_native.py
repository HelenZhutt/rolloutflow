import numpy as np
import pytest

from rolloutflow import _native


def test_native_plan_groups_shards_and_restores_output_order():
    sizes = np.array([2, 0, 3], dtype=np.int64)
    shard_draws = np.array([0.0, 0.39, 0.4, 0.99], dtype=np.float64)
    row_draws = np.array([0.0, 0.99, 0.0, 0.99], dtype=np.float64)
    offsets, rows, positions = _native.make_sample_plan(
        sizes, shard_draws, row_draws
    )
    assert offsets.tolist() == [0, 2, 2, 4]

    sources = [
        np.array([[10.0, 10.0, 10.0], [11.0, 11.0, 11.0]]),
        np.empty((1, 3)),
        np.array([[20.0, 20.0, 20.0], [21.0, 21.0, 21.0],
                  [22.0, 22.0, 22.0]]),
    ]
    output = np.empty((4, 3))
    for shard in (0, 2):
        begin, end = offsets[shard:shard + 2]
        _native.gather_rows_into(
            sources[shard], rows[begin:end], output, positions[begin:end]
        )
    assert output[:, 0].tolist() == [10.0, 11.0, 20.0, 22.0]


def test_native_plan_rejects_invalid_random_draws():
    with pytest.raises(ValueError, match=r"\[0, 1\)"):
        _native.make_sample_plan(
            np.array([1], dtype=np.int64),
            np.array([1.0], dtype=np.float64),
            np.array([0.5], dtype=np.float64),
        )
