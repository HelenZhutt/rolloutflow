import pickle

import numpy as np
import pytest

from rolloutflow.checkpoint import load_checkpoint, save_checkpoint


def test_checkpoint_atomic_round_trip(tmp_path):
    path = tmp_path / "state.ckpt"
    payload = {"step": 7, "array": np.arange(5)}
    save_checkpoint(path, payload)
    restored = load_checkpoint(path)
    assert restored["step"] == 7
    assert np.array_equal(restored["array"], payload["array"])
    assert list(tmp_path.iterdir()) == [path]


def test_checkpoint_rejects_unknown_format(tmp_path):
    path = tmp_path / "bad.ckpt"
    with path.open("wb") as handle:
        pickle.dump({"format": "other"}, handle)
    with pytest.raises(ValueError):
        load_checkpoint(path)
