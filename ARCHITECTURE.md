# RolloutFlow architecture

## Data plane

Actors run CartPole or Acrobot with NumPy inference and collect transitions in a local batch. In shared-memory modes the Actor writes that batch directly into the replay ring. In queue modes a collector thread in the learner process does it.

`ReplayRing` is a circular buffer in shared memory protected by one process-shared lock. `ShardedReplay` partitions storage and locks; Actor *i* writes only to shard *i*. The learner reads the shard occupancies, assigns each sample to a shard in proportion to occupancy, and copies rows out while holding one shard lock at a time. In `native_sharded`, C++ builds that plan and gathers rows directly into the output array. NumPy supplies the random numbers, so sampling is reproducible from a seed.

Occupancies are read one shard at a time, so under concurrent writes the sampling distribution is uniform over a slightly stale snapshot.

## Budget and warm-up

`reserved[i]` counts environment steps claimed by Actor *i*. Its sum is the global production count, checked under one lock. Each ring counts rows committed per producer. The difference between the two is what a crash can lose.

Warm-up waits for **committed** rows. It must not wait for **resident** rows: Actors run at different speeds, so a fast shard overwrites its own data while a slow one is partly empty. With 512 budgeted rows over two 256-row shards, any split other than 256/256 leaves fewer than 512 resident rows forever.

## Learner

`flat.py` aliases all model parameters and gradients to one contiguous tensor. Clipping and Adam then handle one tensor instead of six. This helps small networks only; use `--parameter-layout per_tensor` for large ones.

## Failure handling

The supervisor is a thread in the learner process that waits on Actor process sentinels. It has to be a separate thread, because a learner blocked on an abandoned lock could never run the code that repairs it.

```mermaid
sequenceDiagram
  participant A as Actor i
  participant R as Replay
  participant S as Supervisor
  participant L as Learner
  A->>R: lock, record pid, set intent, copy rows
  A--xR: SIGKILL
  L->>R: waits for the lock
  S->>S: sentinel fires, process reaped
  S->>R: lock owner is the dead pid: roll back, release
  R-->>L: continues with intact rows
  S->>S: refund reserved minus committed steps
  S->>A: restart with a new random stream
```

**Lock ownership.** `OwnedLock` stores the holder's pid after acquiring. The supervisor releases a lock only after the recorded owner has been reaped. A process can also die between acquiring and recording. If a lock stays held without an owner for 0.5 s, it is treated as abandoned.

**Torn writes.** An insert sets `intent = count + n`, copies the rows, then sets `count`. If `intent > count` during recovery, the copy was interrupted. Visible slots in that range are overwritten with copies of intact rows, and the count stays unchanged. This briefly duplicates up to one batch of rows in the buffer, but no reader sees a partial row.

**Stop flag.** `multiprocessing.Event.is_set()` takes an internal lock and would be another way to deadlock, so shutdown uses a plain shared byte.

**Learner death.** Each Actor has a watchdog thread that exits when its parent disappears. Training resumes from the last atomic checkpoint, which holds the model, target network, optimizer, random state and replay contents.

**Warm standby.** With `--standby 1`, one extra process finishes its imports and then waits on a pipe. After a failure the supervisor repairs shared state as above, sends the standby the failed Actor's id, and starts a new standby. If the standby is dead, the supervisor starts a fresh process instead.

**Not covered.** `multiprocessing.Queue` has internal locks that cannot be repaired, so `--failure-kind sigkill` is rejected in queue modes. Host failure and a second failure inside the supervisor are out of scope.

## Flow control

With `--flow-control adaptive`, an Actor adds a bounded delay based on the largest of three pressures: production ahead of the target replay ratio, buffer fill above the high-water mark, and policy lag. It never blocks indefinitely.
