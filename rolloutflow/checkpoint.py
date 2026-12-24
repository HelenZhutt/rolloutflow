"""Atomic local checkpoints for learner, replay and recovery metadata."""
import os
import pickle
import tempfile
import time
from pathlib import Path


CHECKPOINT_VERSION = 1


def save_checkpoint(path, payload):
    """Atomically replace *path* after flushing a complete checkpoint."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    envelope = {
        "format": "rolloutflow-checkpoint",
        "version": CHECKPOINT_VERSION,
        "saved_unix_s": time.time(),
        "payload": payload,
    }
    fd, temporary = tempfile.mkstemp(prefix=destination.name + ".",
                                     suffix=".tmp", dir=destination.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            pickle.dump(envelope, handle, protocol=pickle.HIGHEST_PROTOCOL)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def load_checkpoint(path):
    """Load a trusted local RolloutFlow checkpoint.

    Pickle is intentionally used because PyTorch optimizer state contains tensor
    objects. Never load a checkpoint from an untrusted source.
    """
    with open(path, "rb") as handle:
        envelope = pickle.load(handle)
    if (not isinstance(envelope, dict)
            or envelope.get("format") != "rolloutflow-checkpoint"
            or envelope.get("version") != CHECKPOINT_VERSION):
        raise ValueError("unsupported or corrupt RolloutFlow checkpoint")
    return envelope["payload"]
