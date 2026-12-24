"""Fixed-data, fixed-update NumPy DQN control experiment.

This experiment deliberately separates replay-system throughput from learning:
both architectures receive the same pre-generated CartPole transitions and the
same number of optimizer updates. It is a correctness/control experiment, not
a claim that NumPy is a production learner.
"""
import argparse
import csv
import multiprocessing as mp
import os
import time

import numpy as np

from .replay import ReplayRing, ShardedReplay

WIDTH = 15


class NumpyDQN:
    def __init__(self, seed=0, hidden=32, learning_rate=1e-3):
        rng = np.random.default_rng(seed)
        self.w1 = rng.normal(0, np.sqrt(2 / 4), (4, hidden))
        self.b1 = np.zeros(hidden)
        self.w2 = rng.normal(0, np.sqrt(2 / hidden), (hidden, 2))
        self.b2 = np.zeros(2)
        self.learning_rate = learning_rate

    def copy(self):
        other = NumpyDQN()
        other.w1, other.b1 = self.w1.copy(), self.b1.copy()
        other.w2, other.b2 = self.w2.copy(), self.b2.copy()
        other.learning_rate = self.learning_rate
        return other

    def predict(self, states):
        hidden = np.maximum(states @ self.w1 + self.b1, 0)
        return hidden @ self.w2 + self.b2

    def train_batch(self, batch, target, gamma=0.99):
        states = batch[:, 2:6]
        actions = batch[:, 6].astype(np.int64)
        rewards = batch[:, 7]
        next_states = batch[:, 8:12]
        done = batch[:, 12]
        hidden_pre = states @ self.w1 + self.b1
        hidden = np.maximum(hidden_pre, 0)
        q_values = hidden @ self.w2 + self.b2
        targets = rewards + gamma * (1 - done) * target.predict(next_states).max(axis=1)
        errors = q_values[np.arange(len(batch)), actions] - targets
        loss = float(np.mean(errors ** 2))
        grad_q = np.zeros_like(q_values)
        grad_q[np.arange(len(batch)), actions] = 2 * errors / len(batch)
        grad_w2 = hidden.T @ grad_q
        grad_b2 = grad_q.sum(axis=0)
        grad_hidden = (grad_q @ self.w2.T) * (hidden_pre > 0)
        grad_w1 = states.T @ grad_hidden
        grad_b1 = grad_hidden.sum(axis=0)
        # Clipping keeps the small educational implementation numerically safe.
        for gradient in (grad_w1, grad_b1, grad_w2, grad_b2):
            np.clip(gradient, -10, 10, out=gradient)
        self.w1 -= self.learning_rate * grad_w1
        self.b1 -= self.learning_rate * grad_b1
        self.w2 -= self.learning_rate * grad_w2
        self.b2 -= self.learning_rate * grad_b2
        return loss


def collect_transitions(records, actors, seed):
    import gymnasium as gym

    rows = []
    per_actor = [records // actors + (actor < records % actors) for actor in range(actors)]
    for actor, count in enumerate(per_actor):
        env = gym.make("CartPole-v1")
        rng = np.random.default_rng(seed + actor * 997)
        state, _ = env.reset(seed=seed + actor * 997)
        try:
            for _ in range(count):
                action = int(rng.integers(0, 2))
                next_state, reward, terminated, truncated, _ = env.step(action)
                rows.append([time.monotonic(), 0, *state, action, reward, *next_state,
                             int(terminated), 0, actor])
                state = next_state
                if terminated or truncated:
                    state, _ = env.reset()
        finally:
            env.close()
    return np.asarray(rows, dtype=np.float64)


def evaluate(model, seed, episodes=5):
    import gymnasium as gym

    env = gym.make("CartPole-v1")
    scores = []
    try:
        for episode in range(episodes):
            state, _ = env.reset(seed=100000 + seed * 100 + episode)
            score = 0.0
            while True:
                action = int(model.predict(np.asarray(state)[None, :]).argmax())
                state, reward, terminated, truncated, _ = env.step(action)
                score += reward
                if terminated or truncated:
                    break
            scores.append(score)
    finally:
        env.close()
    return float(np.mean(scores))


def run(architecture, records=5000, updates=500, actors=4, batch_size=64, seed=0):
    rows = collect_transitions(records, actors, seed)
    ctx = mp.get_context("spawn")
    if architecture == "global":
        replay = ReplayRing(ctx, records, WIDTH)
        replay.insert(rows)
    elif architecture in ("sharded", "per_actor"):
        replay = ShardedReplay(ctx, records, WIDTH, actors)
        for actor in range(actors):
            actor_rows = rows[rows[:, -1] == actor]
            replay.insert(actor_rows, shard=actor)
    else:
        raise ValueError("architecture must be global, sharded or per_actor")
    model = NumpyDQN(seed)
    target = model.copy()
    rng = np.random.default_rng(seed + 12345)
    start = time.monotonic()
    loss = float("nan")
    for step in range(1, updates + 1):
        loss = model.train_batch(replay.sample(batch_size, rng), target)
        if step % 100 == 0:
            target = model.copy()
    elapsed = time.monotonic() - start
    profile = replay.profile()
    profile.setdefault("shards", 1)
    return {
        "architecture": architecture, "seed": seed, "records": records,
        "updates": updates, "actors": actors, "batch_size": batch_size,
        "elapsed_s": elapsed, "updates_per_s": updates / elapsed,
        "final_loss": loss, "eval_reward": evaluate(model, seed),
        **profile,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--architectures", nargs="+",
                        choices=["global", "sharded", "per_actor"],
                        default=["global", "sharded"])
    parser.add_argument("--records", type=int, default=5000)
    parser.add_argument("--updates", type=int, default=500)
    parser.add_argument("--actors", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--out", default="results/controlled_training.csv")
    args = parser.parse_args()
    if min(args.records, args.updates, args.actors, args.batch_size) <= 0:
        parser.error("sizes must be positive")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as handle:
        writer = None
        for seed in args.seeds:
            for architecture in args.architectures:
                result = run(architecture, args.records, args.updates,
                             args.actors, args.batch_size, seed)
                if writer is None:
                    writer = csv.DictWriter(handle, fieldnames=list(result),
                                            lineterminator="\n")
                    writer.writeheader()
                writer.writerow(result)
                handle.flush()
                print(result, flush=True)


if __name__ == "__main__":
    main()
