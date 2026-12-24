import numpy as np

from rolloutflow.controlled import NumpyDQN


def test_numpy_dqn_updates_parameters_with_finite_loss():
    rng = np.random.default_rng(4)
    batch = np.zeros((64, 15))
    batch[:, 2:6] = rng.normal(size=(64, 4))
    batch[:, 6] = rng.integers(0, 2, size=64)
    batch[:, 7] = rng.normal(size=64)
    batch[:, 8:12] = rng.normal(size=(64, 4))
    batch[:, 12] = rng.integers(0, 2, size=64)
    model = NumpyDQN(seed=1)
    target = model.copy()
    before = model.w1.copy()
    loss = model.train_batch(batch, target)
    assert np.isfinite(loss)
    assert not np.array_equal(before, model.w1)
