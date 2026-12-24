import csv
import json
import multiprocessing as mp
import subprocess
import sys
import time

import numpy as np
import psutil
import pytest

from rolloutflow import train
from rolloutflow.checkpoint import load_checkpoint
from rolloutflow.locks import StopFlag
from rolloutflow.transport import Transport


def _args(tmp_path, **overrides):
    values = {"mode": "native_sharded", "actors": 2, "steps": 5, "env_steps": 512,
              "capacity": 512, "batch": 8, "eval_every": 5, "device": "cpu",
              "actor_delay_ms": 0.0, "out": str(tmp_path / "run.csv"),
              "profile_out": str(tmp_path / "run.json")}
    values.update(overrides)
    args = train.build_parser().parse_args([])
    for key, value in values.items():
        assert hasattr(args, key)
        setattr(args, key, value)
    return args


def _rows(count, actor):
    rows = np.zeros((count, train.WIDTH))
    rows[:, -1] = actor
    return rows


def test_warmup_completes_when_a_fast_shard_overwrites_itself():
    # CI failure: 512 budgeted rows split 300/212 over two 256-row shards leave
    # only 468 resident rows, so a resident-size condition can never be met.
    transport = Transport(mp.get_context("spawn"), "native_sharded", 512, train.WIDTH,
                          actors=2)
    transport.send(_rows(300, 0))
    assert not train.warmup_complete(transport.ring, 512)
    transport.send(_rows(212, 1))
    assert transport.ring.size() == 468
    assert train.warmup_complete(transport.ring, 512)


@pytest.mark.parametrize("mode", ["sharded", "native_sharded", "per_actor", "shared",
                                  "queue"])
def test_minimal_budget_trains_with_uneven_shards(tmp_path, mode):
    # Three Actors would need a perfect 171/171/170 split to fill every shard.
    args = _args(tmp_path, mode=mode, actors=3)
    train.run_training(args)
    with open(args.out) as handle:
        row = list(csv.DictReader(handle))[-1]
    assert int(row["inserted"]) == int(row["generated"]) == 512


def test_phase_profile_accounts_for_learner_wall_time(tmp_path):
    args = _args(tmp_path, steps=200, env_steps=2000, capacity=2000, eval_every=200)
    train.run_training(args)
    with open(args.profile_out) as handle:
        profile = json.load(handle)
    covered = sum(profile["learner_phases_s"].values())
    assert 0.8 * profile["learner_wall_s"] < covered <= profile["learner_wall_s"] * 1.001
    assert sum(actor["steps"] for actor in profile["actors"]) == 2000


@pytest.mark.parametrize("mode", ["native_sharded", "shared", "queue"])
def test_safe_failure_keeps_budget_exact(tmp_path, mode):
    args = _args(tmp_path, mode=mode, steps=50, env_steps=6000, capacity=6000,
                 eval_every=50, inject_failure_step=10, actor_delay_ms=0.2)
    result = train.run_training(args)
    assert result["actor_restarts"] == 1
    assert result["faults"][0]["lost_transitions"] == 0


@pytest.mark.parametrize("mode", ["native_sharded", "shared"])
def test_sigkill_refunds_lost_steps_and_does_not_duplicate(tmp_path, mode):
    args = _args(tmp_path, mode=mode, steps=50, env_steps=6000, capacity=12000,
                 eval_every=50, batch=32, inject_failure_step=10, actor_delay_ms=0.2,
                 failure_kind="sigkill", checkpoint=str(tmp_path / "end.ckpt"))
    result = train.run_training(args)
    fault = result["faults"][0]
    assert fault["exitcode"] == -9 and fault["restarted"]
    assert 0 <= fault["lost_transitions"] <= 32
    replay = load_checkpoint(args.checkpoint)["replay"]
    shards = replay.get("shards", [replay])
    assert sum(shard["count"] for shard in shards) == 6000
    rows = np.concatenate([shard["data"][:shard["count"]] for shard in shards])
    # A restarted Actor must not repeat its predecessor's trajectory.
    assert len(np.unique(rows[:, 2:12], axis=0)) == 6000


def test_resume_continues_from_committed_budget(tmp_path):
    checkpoint = str(tmp_path / "state.ckpt")
    train.run_training(_args(tmp_path, checkpoint=checkpoint, checkpoint_every=5))
    args = _args(tmp_path, steps=6, resume=checkpoint, eval_every=1)
    train.run_training(args)
    with open(args.out) as handle:
        assert [int(row["step"]) for row in csv.DictReader(handle)] == [5, 6]


def test_stop_flag():
    flag = StopFlag(mp.get_context("spawn"))
    assert not flag.is_set()
    flag.set()
    assert flag.is_set()


def test_actors_exit_when_learner_is_killed(tmp_path):
    command = [sys.executable, "-m", "rolloutflow.train", "--mode", "native_sharded",
               "--steps", "1000000", "--eval-every", "1000000", "--device", "cpu",
               "--out", str(tmp_path / "run.csv")]
    learner = subprocess.Popen(command)
    try:
        parent = psutil.Process(learner.pid)
        deadline = time.monotonic() + 30
        actors = []
        while len(actors) < 2 and time.monotonic() < deadline:
            actors = [p for p in parent.children() if "spawn_main" in " ".join(p.cmdline())]
            time.sleep(0.05)
        assert len(actors) == 2
        time.sleep(1.5)
    finally:
        learner.kill()
        learner.wait()
    _, alive = psutil.wait_procs(actors, timeout=5)
    for process in alive:
        process.kill()
    assert not alive


def test_actor_and_learner_networks_agree():
    import torch
    from torch import nn

    size, hidden, actions = 6, 32, 3
    model = nn.Sequential(nn.Linear(size, hidden), nn.ReLU(), nn.Linear(hidden, hidden),
                          nn.ReLU(), nn.Linear(hidden, actions))
    flat = np.concatenate([p.detach().numpy().ravel() for p in model.parameters()])
    params = train.unpack(flat, train.model_shapes(size, hidden, actions))
    state = np.linspace(-1, 1, size, dtype=np.float32)
    np.testing.assert_allclose(train.predict(state, params),
                               model(torch.as_tensor(state)).detach().numpy(), atol=1e-5)


def test_acrobot_rows_and_larger_network(tmp_path):
    args = _args(tmp_path, env="Acrobot-v1", hidden=128, env_work=50, steps=20,
                 eval_every=20, checkpoint=str(tmp_path / "end.ckpt"))
    train.run_training(args)
    shards = load_checkpoint(args.checkpoint)["replay"]["shards"]
    rows = np.concatenate([s["data"][:min(s["count"], len(s["data"]))] for s in shards])
    assert rows.shape[1] == 19
    # cos/sin pairs in the state and next state lie on the unit circle.
    for column in (2, 4, 10, 12):
        np.testing.assert_allclose(rows[:, column] ** 2 + rows[:, column + 1] ** 2, 1,
                                   atol=1e-5)
    assert set(rows[:, 8]) <= {0.0, 1.0, 2.0} and set(rows[:, 16]) <= {0.0, 1.0}
    with pytest.raises(ValueError, match="different env"):
        train.run_training(_args(tmp_path, steps=30, resume=args.checkpoint))


@pytest.mark.parametrize("mode", ["native_sharded", "shared"])
def test_standby_takes_over_after_sigkill(tmp_path, mode):
    # Fail early: on a slow learner the Actors could otherwise finish first.
    args = _args(tmp_path, mode=mode, steps=50, env_steps=9000, capacity=18000,
                 eval_every=50, inject_failure_step=10, actor_delay_ms=0.2,
                 failure_kind="sigkill", standby=1, checkpoint=str(tmp_path / "end.ckpt"))
    result = train.run_training(args)
    fault = result["faults"][0]
    assert fault["takeover"] == "standby" and fault["first_insert_s"] is not None
    replay = load_checkpoint(args.checkpoint)["replay"]
    shards = replay.get("shards", [replay])
    assert sum(shard["count"] for shard in shards) == 9000
    rows = np.concatenate([shard["data"][:shard["count"]] for shard in shards])
    assert len(np.unique(rows[:, 2:12], axis=0)) == 9000


def test_dead_standby_falls_back_to_cold_start(tmp_path, monkeypatch):
    original = train.Supervisor.start

    def start(supervisor):
        process, _ = supervisor.standby[0]
        process.kill()
        process.join()
        original(supervisor)

    monkeypatch.setattr(train.Supervisor, "start", start)
    args = _args(tmp_path, steps=50, env_steps=6000, capacity=6000, eval_every=50,
                 inject_failure_step=10, actor_delay_ms=0.2, failure_kind="sigkill",
                 standby=1)
    fault = train.run_training(args)["faults"][0]
    assert fault["takeover"] == "cold" and fault["restarted"]
