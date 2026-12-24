"""Fault-tolerant asynchronous DQN with replay controls."""
import argparse
import copy
import csv
import ctypes
import json
import math
import multiprocessing as mp
import os
import resource
import sys
import threading
import time

import numpy as np

from .checkpoint import load_checkpoint, save_checkpoint
from .control import FlowPolicy, pacing_delay, sample_fresh
from .flat import flatten_parameters
from .locks import OwnedLock, StopFlag
from .supervisor import Supervisor
from .transport import Batcher, Collector, MODES, Transport

# name -> (state size, number of discrete actions)
ENVIRONMENTS = {"CartPole-v1": (4, 2), "Acrobot-v1": (6, 3)}
WARMUP_ROWS = 512
ACTOR_PHASES = ("startup", "reserve", "params", "infer", "env", "record", "insert",
                "pace", "wall", "cpu", "max_rss_mb", "steps")
LEARNER_PHASES = ("warmup", "sample", "convert", "forward", "backward", "optimizer",
                  "publish", "checkpoint", "drain", "eval")


def row_width(state_size):
    """Row: created, committed, state, action, reward, next state, done, version, actor."""
    return 2 * state_size + 7


WIDTH = row_width(4)


def model_shapes(state_size, hidden, actions):
    return [(hidden, state_size), (hidden,), (hidden, hidden), (hidden,),
            (actions, hidden), (actions,)]


FIELDS = ["mode", "device", "flow_control", "actors", "seed", "step", "elapsed_s",
          "inserted", "generated", "sampled", "replay_ratio", "eval_reward",
          "mean_policy_lag", "policy_lag_p95", "mean_sample_age_ms", "fresh_fraction",
          "sample_time_ms", "loss", "actor_restarts", "actor_recovery_ms",
          "checkpoint_recovery_ms", "startup_s", "pipeline_s", "eval_s",
          "env_steps_per_s", "updates_per_s"]


def unpack(flat, shapes):
    params, offset = [], 0
    for shape in shapes:
        end = offset + int(np.prod(shape))
        params.append(flat[offset:end].reshape(shape))
        offset = end
    return params


def predict(state, params):
    w1, b1, w2, b2, w3, b3 = params
    return w3 @ np.maximum(w2 @ np.maximum(w1 @ state + b1, 0) + b2, 0) + b3


def simulate_work(iterations):
    """Fixed CPU work standing in for an expensive simulator step.

    Unlike a sleep it needs a core, so its duration grows when processes
    compete for the CPU, as a real simulator's would.
    """
    value = 0.5
    for _ in range(iterations):
        value = 0.5 + 0.5 * math.sin(value)
    return value


def _exit_with_parent():
    """End this Actor if the learner disappears without setting the stop flag."""
    mp.parent_process().join()
    os._exit(3)


def _max_rss_mb():
    if sys.platform == "linux":
        # ru_maxrss survives exec and would report the parent's peak here.
        with open("/proc/self/status") as handle:
            for line in handle:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) / 1024
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1 << 20 if sys.platform == "darwin" else 1 << 10)


def _reserve_environment_step(reserved, actor_id, budget, budget_lock):
    """Claim one step of the global budget; per-Actor counts allow refunds."""
    with budget_lock:
        if budget and sum(reserved) >= budget:
            return False
        reserved[actor_id] += 1
        return True


def warmup_complete(replay, target):
    """True once *target* rows have been committed.

    Committed rows are monotonic; resident rows are not a usable progress
    measure. Shards are filled by Actors running at different speeds, so a fast
    shard overwrites its own rows while a slow one is partly empty. With a
    finite production budget the resident size can then stay below the target
    forever, even though every budgeted row was produced.
    """
    return replay.total() >= target


def actor(transport, shared, version, parameter_lock, stop, actor_id, seed,
          base_delay, sampled, reserved, env_budget, budget_lock, flow_policy,
          fault_requests, fault_times, phases, incarnation, env_name="CartPole-v1",
          hidden=64, env_work=0, standby=None):
    clock = time.perf_counter_ns
    born = clock()
    threading.Thread(target=_exit_with_parent, daemon=True).start()
    import gymnasium as gym

    env = gym.make(env_name)
    state_size, actions = ENVIRONMENTS[env_name]
    shapes = model_shapes(state_size, hidden, actions)
    startup = clock() - born
    if standby is not None:
        # Imports are done; wait to take over from a failed Actor.
        while not standby.poll(0.1):
            if stop.is_set():
                env.close()
                return
        actor_id, incarnation = standby.recv()
        born = clock()
    # A restarted Actor needs a new stream: reusing the original seed would
    # replay the trajectory prefix that is already stored in the buffer.
    stream = seed + actor_id * 997 + incarnation * 1_000_003
    state, _ = env.reset(seed=stream)
    rng = np.random.default_rng(stream)
    batcher = Batcher(transport, stop)
    params = None
    local_version = -1
    steps = 0
    spent = dict.fromkeys(ACTOR_PHASES, 0)
    spent["startup"] = startup

    def report():
        spent["insert"] = batcher.flush_ns
        spent["wall"] = clock() - born
        spent["cpu"] = time.process_time_ns()
        spent["steps"] = steps
        spent["max_rss_mb"] = _max_rss_mb()
        base = actor_id * len(ACTOR_PHASES)
        phases[base:base + len(ACTOR_PHASES)] = list(spent.values())

    try:
        while not stop.is_set():
            # Cooperative crash: committed work is preserved. The "sigkill"
            # fault kind covers termination at an arbitrary instruction.
            if fault_requests[actor_id]:
                batcher.flush()
                if transport.queue is not None:
                    transport.queue.close()
                    transport.queue.join_thread()
                fault_times[actor_id] = time.monotonic()
                os._exit(17)
            t0 = clock()
            if not _reserve_environment_step(reserved, actor_id, env_budget, budget_lock):
                break
            t1 = clock()
            if steps % 32 == 0 or params is None:
                with parameter_lock:
                    if version.value != local_version:
                        params = unpack(np.frombuffer(shared, dtype=np.float32).copy(),
                                        shapes)
                        local_version = version.value
            t2 = clock()
            epsilon = max(0.05, 1.0 - 0.95 * local_version / 2500)
            action = (int(rng.integers(0, actions)) if rng.random() < epsilon
                      else int(predict(state, params).argmax()))
            t3 = clock()
            next_state, reward, terminated, truncated, _ = env.step(action)
            if env_work:
                simulate_work(env_work)
            t4 = clock()
            row = np.array([time.monotonic(), 0, *state, action, reward, *next_state,
                            int(terminated), local_version, actor_id], dtype=np.float64)
            flushed = batcher.flush_ns
            batcher.add(row)
            t5 = clock()
            state = next_state
            if terminated or truncated:
                state, _ = env.reset()
            t6 = clock()
            steps += 1
            spent["reserve"] += t1 - t0
            spent["params"] += t2 - t1
            spent["infer"] += t3 - t2
            spent["env"] += t4 - t3 + t6 - t5
            spent["record"] += t5 - t4 - (batcher.flush_ns - flushed)
            delay = base_delay
            if flow_policy is not None and steps % 16 == 0:
                inserted = transport.ring.total()
                delay += pacing_delay(flow_policy, inserted, sampled.value,
                                      transport.ring.size(), transport.ring.capacity,
                                      max(0, version.value - local_version))
            if delay:
                time.sleep(delay)
            spent["pace"] += clock() - t6
        batcher.flush()
    finally:
        report()
        env.close()


def _select_device(torch, requested):
    if requested != "auto":
        if requested == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        if requested == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS requested but unavailable")
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _cpu_tree(value):
    if hasattr(value, "detach") and hasattr(value, "cpu"):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: _cpu_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu_tree(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu_tree(item) for item in value)
    return copy.deepcopy(value)


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=MODES, default="queue")
    parser.add_argument("--actors", type=int, default=2)
    parser.add_argument("--env", choices=list(ENVIRONMENTS), default="CartPole-v1")
    parser.add_argument("--env-work", type=int, default=0,
                        help="extra CPU loop iterations per environment step")
    parser.add_argument("--hidden", type=int, default=64, help="units per hidden layer")
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--env-steps", type=int, default=0,
                        help="fixed global production budget; 0 means unlimited")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--capacity", type=int, default=20000)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--learner-batch", type=int, default=64)
    parser.add_argument("--parameter-layout", choices=["flat", "per_tensor"],
                        default="flat", help="learner parameter storage for Adam/clipping")
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--sync-every", type=int, default=100)
    parser.add_argument("--actor-delay-ms", type=float, default=0.2)
    parser.add_argument("--flow-control", choices=["none", "adaptive"], default="none")
    parser.add_argument("--target-replay-ratio", type=float, default=1.0)
    parser.add_argument("--high-watermark", type=float, default=0.8)
    parser.add_argument("--flow-max-delay-ms", type=float, default=5.0)
    parser.add_argument("--max-policy-lag", type=int, default=0,
                        help="freshness-aware sampling threshold; 0 disables it")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    parser.add_argument("--checkpoint")
    parser.add_argument("--checkpoint-every", type=int, default=0)
    parser.add_argument("--resume")
    parser.add_argument("--inject-failure-step", type=int, default=0)
    parser.add_argument("--inject-failure-actor", type=int, default=0)
    parser.add_argument("--failure-kind", choices=["safe", "sigkill"], default="safe",
                        help="exit between replay operations, or SIGKILL anywhere")
    parser.add_argument("--max-actor-restarts", type=int, default=1)
    parser.add_argument("--standby", type=int, default=0,
                        help="pre-started idle Actors that take over after a failure")
    parser.add_argument("--profile-out", help="write a phase breakdown as JSON")
    parser.add_argument("--out", default="results/train.csv")
    return parser


def run_training(args):
    import gymnasium as gym
    import torch
    from torch import nn

    if (min(args.actors, args.steps, args.batch, args.eval_every, args.sync_every,
            args.learner_batch, args.hidden) <= 0
            or args.env_work < 0 or args.standby < 0
            or args.capacity < 512 or args.actor_delay_ms < 0 or args.env_steps < 0
            or args.checkpoint_every < 0 or args.max_actor_restarts < 0
            or not 0 <= args.inject_failure_actor < args.actors):
        raise ValueError("invalid training configuration; capacity >= 512 required")
    if args.env_steps and args.env_steps < WARMUP_ROWS:
        raise ValueError("fixed environment budget must be at least the 512-row warmup")
    if args.failure_kind == "sigkill" and args.mode in ("queue", "batched", "adaptive"):
        raise ValueError("SIGKILL recovery covers shared-memory modes only; "
                         "multiprocessing.Queue holds unrecoverable internal locks")
    device = _select_device(torch, args.device)
    if device.type == "cpu":
        torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    size, n_actions = ENVIRONMENTS[args.env]
    model = nn.Sequential(nn.Linear(size, args.hidden), nn.ReLU(),
                          nn.Linear(args.hidden, args.hidden), nn.ReLU(),
                          nn.Linear(args.hidden, n_actions)).to(device)
    target = copy.deepcopy(model).to(device)
    flat = flatten_parameters(model) if args.parameter_layout == "flat" else None
    trainable = [flat] if flat is not None else list(model.parameters())
    optimizer = torch.optim.Adam(trainable, lr=1e-3)
    ctx = mp.get_context("spawn")
    transport = Transport(ctx, args.mode, args.capacity, row_width(size), args.batch,
                          actors=args.actors)
    shared = ctx.RawArray(ctypes.c_float, sum(p.numel() for p in trainable))
    version = ctx.RawValue(ctypes.c_longlong, 0)
    sampled = ctx.RawValue(ctypes.c_longlong, 0)
    reserved = ctx.RawArray(ctypes.c_longlong, args.actors)
    actor_phases = ctx.RawArray(ctypes.c_double, args.actors * len(ACTOR_PHASES))
    fault_requests = ctx.RawArray(ctypes.c_byte, args.actors)
    fault_times = ctx.RawArray(ctypes.c_double, args.actors)
    parameter_lock, budget_lock, stop = OwnedLock(ctx), OwnedLock(ctx), StopFlag(ctx)
    phase = dict.fromkeys(LEARNER_PHASES, 0.0)
    start_step, recovery_ms = 0, 0.0

    if args.resume:
        before_recovery = time.monotonic()
        saved = load_checkpoint(args.resume)
        expected = {"mode": args.mode, "actors": args.actors, "capacity": args.capacity}
        optional = {"parameter_layout": "per_tensor", "env": "CartPole-v1", "hidden": 64}
        if any(saved["config"].get(key) != value for key, value in expected.items()):
            raise ValueError("resume configuration does not match checkpoint")
        for key, default in optional.items():
            if saved["config"].get(key, default) != getattr(args, key):
                raise ValueError(f"checkpoint uses a different {key}")
        model.load_state_dict(saved["model"])
        target.load_state_dict(saved["target"])
        optimizer.load_state_dict(saved["optimizer"])
        for state in optimizer.state.values():
            for key, value in state.items():
                if hasattr(value, "to"):
                    state[key] = value.to(device)
        transport.ring.restore(saved["replay"])
        start_step = int(saved["step"])
        version.value = int(saved["model_version"])
        sampled.value = int(saved.get("sampled", start_step * args.learner_batch))
        # Only committed rows count: a step reserved but still pending in an
        # Actor's local batch died with the previous process.
        reserved[:] = [transport.ring.committed_by(a) for a in range(args.actors)]
        rng.bit_generator.state = saved["numpy_rng_state"]
        if "torch_rng_state" in saved:
            torch.set_rng_state(saved["torch_rng_state"])
        recovery_ms = (time.monotonic() - before_recovery) * 1000

    def publish(step):
        with parameter_lock:
            flat = np.concatenate([value.detach().cpu().numpy().ravel()
                                   for value in model.parameters()])
            np.frombuffer(shared, dtype=np.float32)[:] = flat
            version.value = step

    def evaluate():
        env = gym.make(args.env)
        scores = []
        try:
            for episode in range(5):
                state, _ = env.reset(seed=100000 + args.seed * 100 + episode)
                score = 0.0
                while True:
                    with torch.no_grad():
                        values = model(torch.as_tensor(state, dtype=torch.float32,
                                                       device=device).unsqueeze(0))
                    state, reward, terminated, truncated, _ = env.step(int(values.argmax()))
                    score += reward
                    if terminated or truncated:
                        break
                scores.append(score)
        finally:
            env.close()
        return float(np.mean(scores))

    def write_checkpoint(step):
        if not args.checkpoint:
            return
        save_checkpoint(args.checkpoint, {
            "config": {"mode": args.mode, "actors": args.actors,
                       "capacity": args.capacity, "batch": args.batch,
                       "parameter_layout": args.parameter_layout, "env": args.env,
                       "hidden": args.hidden},
            "step": step, "model_version": int(version.value),
            "model": _cpu_tree(model.state_dict()),
            "target": _cpu_tree(target.state_dict()),
            "optimizer": _cpu_tree(optimizer.state_dict()),
            "numpy_rng_state": copy.deepcopy(rng.bit_generator.state),
            "torch_rng_state": torch.get_rng_state(),
            "sampled": int(sampled.value),
            "replay": transport.ring.snapshot(),
        })

    flow_policy = None
    if args.flow_control == "adaptive":
        flow_policy = FlowPolicy(args.target_replay_ratio, args.high_watermark,
                                 max(1, args.max_policy_lag or args.sync_every * 2),
                                 args.flow_max_delay_ms)
    publish(start_step)

    def spawn_actor(actor_id, incarnation=0, standby=None):
        process = ctx.Process(target=actor,
                              args=(transport, shared, version, parameter_lock, stop,
                                    actor_id, args.seed, args.actor_delay_ms / 1000,
                                    sampled, reserved, args.env_steps, budget_lock,
                                    flow_policy, fault_requests, fault_times,
                                    actor_phases, incarnation, args.env, args.hidden,
                                    args.env_work, standby))
        process.start()
        return process

    def spawn_standby():
        receiver, sender = ctx.Pipe(duplex=False)
        process = spawn_actor(-1, standby=receiver)
        receiver.close()
        return process, sender

    # Validate the append target before any process exists.
    append = bool(args.resume and os.path.exists(args.out) and os.path.getsize(args.out))
    if append:
        with open(args.out, newline="") as handle:
            if next(csv.reader(handle)) != FIELDS:
                raise ValueError(f"{args.out} was written with different columns")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    start = time.monotonic()
    workers = {actor_id: spawn_actor(actor_id) for actor_id in range(args.actors)}
    collector = Collector(transport)
    collector.start()
    supervisor = Supervisor(spawn_actor, workers, transport, (parameter_lock, budget_lock),
                            reserved, budget_lock, args.env_steps, args.max_actor_restarts,
                            fault_requests, fault_times, trace=bool(args.profile_out),
                            spawn_standby=spawn_standby, standbys=args.standby)
    supervisor.start()

    def check_health():
        if supervisor.error:
            raise RuntimeError(f"actor supervision failed: {supervisor.error}") \
                from supervisor.error
        if collector.error:
            raise RuntimeError("collector exited") from collector.error

    def wait_for_rows(target, what):
        """Wait for committed rows; stop at once if no one can produce them."""
        deadline = time.monotonic() + 60
        while not warmup_complete(transport.ring, target):
            check_health()
            finished = all(process is None for process in list(workers.values()))
            if (finished and transport.queue is None) or time.monotonic() > deadline:
                if transport.ring.total() >= target:
                    break
                check_health()
                raise RuntimeError(
                    f"{what} stalled: committed={transport.ring.total()}/{target}, "
                    f"resident={transport.ring.size()}, reserved={list(reserved)}, "
                    f"actors_finished={finished}")
            time.sleep(0.002)

    failure_injected = False
    lags, ages, fresh = [], [], []
    try:
        before = time.monotonic()
        wait_for_rows(WARMUP_ROWS, "actor warmup")
        phase["warmup"] = time.monotonic() - before
        if args.resume:
            print(f"resumed at step {start_step}", flush=True)
        warm_rows = transport.ring.total()
        train_start = time.monotonic()

        with open(args.out, "a" if append else "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS, lineterminator="\n")
            if not append:
                writer.writeheader()
            for step in range(start_step + 1, args.steps + 1):
                if (not failure_injected and args.inject_failure_step
                        and step >= args.inject_failure_step):
                    if args.failure_kind == "sigkill":
                        failure_injected = supervisor.kill(args.inject_failure_actor)
                    else:
                        fault_requests[args.inject_failure_actor] = 1
                        failure_injected = True
                check_health()
                t0 = time.monotonic()
                if args.max_policy_lag:
                    batch, fresh_fraction = sample_fresh(
                        transport.ring, args.learner_batch, rng, step, args.max_policy_lag)
                else:
                    batch = transport.ring.sample(args.learner_batch, rng)
                    fresh_fraction = 1.0
                t1 = time.monotonic()
                phase["sample"] += t1 - t0
                sampled.value += len(batch)
                lags.append(np.maximum(0, step - batch[:, 2 * size + 5]))
                ages.append((t1 - batch[:, 0]) * 1000)
                fresh.append(fresh_fraction)
                states = torch.as_tensor(batch[:, 2:2 + size], dtype=torch.float32, device=device)
                actions = torch.as_tensor(batch[:, 2 + size], dtype=torch.long,
                                          device=device).unsqueeze(1)
                rewards = torch.as_tensor(batch[:, 3 + size], dtype=torch.float32, device=device)
                next_states = torch.as_tensor(batch[:, 4 + size:4 + 2 * size], dtype=torch.float32,
                                              device=device)
                done = torch.as_tensor(batch[:, 4 + 2 * size], dtype=torch.float32, device=device)
                t2 = time.monotonic()
                q_values = model(states).gather(1, actions).squeeze(1)
                with torch.no_grad():
                    expected_q = rewards + 0.99 * (1 - done) * target(next_states).max(1).values
                loss = nn.functional.smooth_l1_loss(q_values, expected_q)
                t3 = time.monotonic()
                if flat is None:
                    optimizer.zero_grad()
                else:
                    flat.grad.zero_()
                loss.backward()
                t4 = time.monotonic()
                nn.utils.clip_grad_norm_(trainable, 10)
                optimizer.step()
                t5 = time.monotonic()
                if step % args.sync_every == 0:
                    target.load_state_dict(model.state_dict())
                    publish(step)
                t6 = time.monotonic()
                if args.checkpoint_every and step % args.checkpoint_every == 0:
                    write_checkpoint(step)
                phase["convert"] += t2 - t1
                phase["forward"] += t3 - t2
                phase["backward"] += t4 - t3
                phase["optimizer"] += t5 - t4
                phase["publish"] += t6 - t5
                phase["checkpoint"] += time.monotonic() - t6
                if step % args.eval_every == 0 or step == args.steps:
                    # A fixed-budget comparison is complete only after every
                    # reserved environment step has reached replay. Otherwise a
                    # fast learner could finish while slow/throttled Actors have
                    # consumed less data than the control group.
                    if step == args.steps and args.env_steps:
                        before = time.monotonic()
                        wait_for_rows(args.env_steps, "fixed environment budget")
                        phase["drain"] = time.monotonic() - before
                    # Snapshot metrics before evaluation, whose duration must
                    # not inflate throughput or the age of sampled data.
                    now = time.monotonic()
                    inserted, generated = transport.ring.total(), sum(reserved)
                    row_lags, row_ages = np.concatenate(lags), np.concatenate(ages)
                    pipeline_s = now - train_start - phase["eval"]
                    before = time.monotonic()
                    score = evaluate()
                    phase["eval"] += time.monotonic() - before
                    events = supervisor.events
                    record = {
                        "mode": args.mode, "device": str(device),
                        "flow_control": args.flow_control, "actors": args.actors,
                        "seed": args.seed, "step": step,
                        "elapsed_s": time.monotonic() - start,
                        "inserted": inserted, "generated": generated,
                        "sampled": int(sampled.value),
                        "replay_ratio": sampled.value / max(1, generated),
                        "eval_reward": score,
                        "mean_policy_lag": float(np.mean(row_lags)),
                        "policy_lag_p95": float(np.percentile(row_lags, 95)),
                        "mean_sample_age_ms": float(np.mean(row_ages)),
                        "fresh_fraction": float(np.mean(fresh)),
                        "sample_time_ms": phase["sample"] * 1000, "loss": loss.item(),
                        "actor_restarts": supervisor.restarts,
                        "actor_recovery_ms": sum(e["restart_call_ms"] for e in events),
                        "checkpoint_recovery_ms": recovery_ms,
                        "startup_s": phase["warmup"], "pipeline_s": pipeline_s,
                        "eval_s": phase["eval"],
                        "env_steps_per_s": (inserted - warm_rows) / pipeline_s,
                        "updates_per_s": (step - start_step) / pipeline_s,
                    }
                    lags, ages, fresh = [], [], []
                    writer.writerow(record)
                    handle.flush()
                    print(record, flush=True)
            before = time.monotonic()
            write_checkpoint(args.steps)
            phase["checkpoint"] += time.monotonic() - before
        learner_wall = time.monotonic() - start
    finally:
        # Stop supervising first, or shutdown would look like a crash.
        stop.set()
        supervisor.close()
        for worker in [*workers.values(), *(p for p, _ in supervisor.standby)]:
            if worker is None:
                continue
            worker.join(timeout=5)
            if worker.is_alive():
                worker.terminate()
                worker.join()
        collector.close()
        if transport.queue is not None:
            transport.queue.close()
    if supervisor.error:
        raise RuntimeError("actor supervision failed") from supervisor.error
    if args.profile_out:
        _write_profile(args, start, learner_wall, phase, actor_phases, supervisor,
                       transport)
    return {"step": args.steps, "actor_restarts": supervisor.restarts,
            "actor_recovery_ms": sum(e["restart_call_ms"] for e in supervisor.events),
            "checkpoint_recovery_ms": recovery_ms, "device": str(device),
            "faults": supervisor.events}


def _write_profile(args, start, learner_wall, phase, actor_phases, supervisor, transport):
    """Phase times are per process. Never add Actors to the learner: they overlap."""
    actors = []
    for actor_id in range(args.actors):
        base = actor_id * len(ACTOR_PHASES)
        values = dict(zip(ACTOR_PHASES, actor_phases[base:base + len(ACTOR_PHASES)]))
        actors.append({key: value if key in ("max_rss_mb", "steps") else value / 1e9
                       for key, value in values.items()})
    trace = [(round(t - start, 5), total) for t, total in supervisor.trace or []]
    faults = [{**event, "fault_time": event["fault_time"] - start}
              for event in supervisor.events]
    os.makedirs(os.path.dirname(args.profile_out) or ".", exist_ok=True)
    with open(args.profile_out, "w") as handle:
        json.dump({"config": vars(args), "learner_wall_s": learner_wall,
                   "learner_phases_s": phase, "learner_cpu_s": time.process_time(),
                   "learner_max_rss_mb": _max_rss_mb(), "actors": actors,
                   "replay_profile": transport.ring.profile(),
                   "replay_bytes": transport.ring.capacity * transport.ring.width * 8,
                   "faults": faults, "trace": trace}, handle)


def main():
    parser = build_parser()
    args = parser.parse_args()
    try:
        run_training(args)
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
