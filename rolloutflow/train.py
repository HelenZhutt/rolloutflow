"""Asynchronous CartPole DQN with interchangeable replay transport."""
import argparse
import csv
import ctypes
import multiprocessing as mp
import os
import time
import numpy as np
from .transport import Transport, Collector, Batcher, MODES

WIDTH = 15
SHAPES = [(64,4), (64,), (64,64), (64,), (2,64), (2,)]
PARAMS = sum(np.prod(shape) for shape in SHAPES)

def unpack(flat):
    params, offset = [], 0
    for shape in SHAPES:
        end = offset + int(np.prod(shape))
        params.append(flat[offset:end].reshape(shape))
        offset = end
    return params

def predict(s, params):
    w1,b1,w2,b2,w3,b3 = params
    return w3 @ np.maximum(w2 @ np.maximum(w1 @ s + b1, 0) + b2, 0) + b3

def actor(t, shared, version, lock, stop, actor_id, seed, delay):
    import gymnasium as gym
    env = gym.make("CartPole-v1")
    s,_ = env.reset(seed=seed+actor_id*997)
    rng = np.random.default_rng(seed+actor_id*997)
    batcher = Batcher(t, stop)
    params = None
    local_version = -1
    steps = 0
    try:
        while not stop.is_set():
            if steps % 32 == 0 or params is None:
                with lock:
                    if version.value != local_version:
                        params = unpack(np.frombuffer(shared,dtype=np.float32).copy())
                        local_version = version.value
            epsilon = max(0.05, 1.0 - 0.95 * local_version / 2500)
            if rng.random() < epsilon:
                action = int(rng.integers(0,2))
            else:
                action = int(predict(s,params).argmax())
            ns,reward,terminated,truncated,_ = env.step(action)
            # True termination masks bootstrapping; time-limit truncation does not.
            row = np.array([time.monotonic(),0,*s,action,reward,*ns,
                            int(terminated),local_version,actor_id],dtype=np.float64)
            batcher.add(row)
            s = ns
            if terminated or truncated:
                s,_ = env.reset()
            steps += 1
            if delay:
                time.sleep(delay)
        batcher.flush()
    finally:
        env.close()
        # For training shutdown the final pending queue messages need not be retained.
        if t.queue is not None:
            t.queue.cancel_join_thread()

def main():
    import gymnasium as gym
    import torch
    from torch import nn
    p = argparse.ArgumentParser()
    p.add_argument("--mode",choices=MODES,default="queue")
    p.add_argument("--actors",type=int,default=2)
    p.add_argument("--steps",type=int,default=3000)
    p.add_argument("--seed",type=int,default=0)
    p.add_argument("--capacity",type=int,default=20000)
    p.add_argument("--batch",type=int,default=32)
    p.add_argument("--eval-every",type=int,default=250)
    p.add_argument("--actor-delay-ms",type=float,default=0.2)
    p.add_argument("--out",default="results/train.csv")
    a=p.parse_args()
    if min(a.actors,a.steps,a.batch,a.eval_every)<=0 or a.capacity<512 or a.actor_delay_ms<0:
        p.error("invalid configuration; capacity >= 512 required")
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    rng=np.random.default_rng(a.seed)
    model=nn.Sequential(nn.Linear(4,64),nn.ReLU(),nn.Linear(64,64),nn.ReLU(),nn.Linear(64,2))
    target=nn.Sequential(nn.Linear(4,64),nn.ReLU(),nn.Linear(64,64),nn.ReLU(),nn.Linear(64,2))
    target.load_state_dict(model.state_dict())
    optimizer=torch.optim.Adam(model.parameters(),lr=1e-3)
    ctx=mp.get_context("spawn")
    t=Transport(ctx,a.mode,a.capacity,WIDTH,a.batch)
    shared=ctx.RawArray(ctypes.c_float,int(PARAMS))
    version=ctx.RawValue(ctypes.c_longlong,0)
    lock,stop=ctx.Lock(),ctx.Event()
    def publish(step):
        with lock:
            np.frombuffer(shared,dtype=np.float32)[:] = np.concatenate(
                [v.detach().cpu().numpy().ravel() for v in model.parameters()])
            version.value=step
    def evaluate():
        env=gym.make("CartPole-v1")
        params=unpack(np.concatenate([v.detach().numpy().ravel() for v in model.parameters()]))
        scores=[]
        try:
            for episode in range(5):
                s,_=env.reset(seed=100000+a.seed*100+episode)
                score=0
                while True:
                    s,r,term,trunc,_=env.step(int(predict(s,params).argmax()))
                    score+=r
                    if term or trunc:
                        break
                scores.append(score)
        finally:
            env.close()
        return float(np.mean(scores))
    publish(0)
    workers=[ctx.Process(target=actor,args=(t,shared,version,lock,stop,i,a.seed,a.actor_delay_ms/1000))
             for i in range(a.actors)]
    collector=Collector(t)
    os.makedirs(os.path.dirname(a.out) or ".",exist_ok=True)
    start=time.monotonic()
    for w in workers: w.start()
    collector.start()
    try:
        while t.ring.size()<512:
            if time.monotonic()-start>60 or any(w.exitcode is not None for w in workers):
                raise RuntimeError("actor warmup failed")
            time.sleep(.01)
        with open(a.out,"w",newline="") as f:
            fields=["mode","actors","seed","step","elapsed_s","inserted","sampled",
                    "eval_reward","mean_policy_lag","sample_time_ms","loss"]
            writer=csv.DictWriter(f,fieldnames=fields)
            writer.writeheader()
            sample_time=0
            for step in range(1,a.steps+1):
                if collector.error or any(w.exitcode is not None for w in workers):
                    raise RuntimeError("actor or collector exited")
                before=time.monotonic()
                batch=t.ring.sample(64,rng)
                sample_time+=time.monotonic()-before
                s=torch.tensor(batch[:,2:6],dtype=torch.float32)
                action=torch.tensor(batch[:,6],dtype=torch.long).unsqueeze(1)
                reward=torch.tensor(batch[:,7],dtype=torch.float32)
                ns=torch.tensor(batch[:,8:12],dtype=torch.float32)
                done=torch.tensor(batch[:,12],dtype=torch.float32)
                q=model(s).gather(1,action).squeeze(1)
                with torch.no_grad():
                    y=reward+0.99*(1-done)*target(ns).max(1).values
                loss=nn.functional.smooth_l1_loss(q,y)
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),10)
                optimizer.step()
                if step%100==0:
                    target.load_state_dict(model.state_dict())
                    publish(step)
                if step%a.eval_every==0 or step==a.steps:
                    score=evaluate()
                    record=dict(mode=a.mode,actors=a.actors,seed=a.seed,step=step,
                                elapsed_s=time.monotonic()-start,inserted=t.ring.total(),
                                sampled=64*step,eval_reward=score,
                                mean_policy_lag=float(np.mean(step-batch[:,13])),
                                sample_time_ms=sample_time*1000,loss=loss.item())
                    writer.writerow(record)
                    f.flush()
                    print(record,flush=True)
    finally:
        stop.set()
        for w in workers:
            w.join(timeout=5)
            if w.is_alive():
                w.terminate()
                w.join()
        collector.close()
        if t.queue is not None: t.queue.close()

if __name__=="__main__":
    main()
