# RolloutFlow Technical Report

## Question

Replay sharding removes most lock waiting, and a C++ sampler is several times faster than a NumPy one. In the first training benchmark built for this project, neither made training faster. When does optimizing replay pay off, and when is something else the bottleneck?

## Answer in brief

1. **Which component matters is predictable.** The slower of two rates sets the pipeline time: Actors producing data, or the learner consuming it. That one-line model predicts 12 held-out workloads with a median error of 1% and a maximum of 12%.
2. **The first benchmark was Actor-bound.** Its Actors sleep for a nominal 0.2 ms per step, so the learner finishes early and waits. A faster learner only waits longer: idle time grows from 165 to 353 ms while pipeline time changes by +0.9% [+0.6, +1.3].
3. **When the learner is critical, the same changes are visible.** Without the sleep, pipeline time changes by -21.2% [-25.3, -16.1]; over 10,000 updates by -22.2% [-23.7, -20.8].
4. **For a small network, the largest removable learner cost is optimizer dispatch, not replay.** Storing parameters in one flat tensor changes 10,000-update pipeline time by -15.4% [-16.7, -14.0] with C++ shards. At 1.06M parameters it no longer helps and costs 2% on average.
5. **The C++ sampler pays off at large batches.** At a learner batch of 1,024 it makes the whole pipeline 1.42× [1.38, 1.46] faster than Python shards; at 64 the benefit is hidden by the Actor-bound setting.
6. **Sharding is not needed at this scale.** No training suite here shows C++ shards faster than the single global lock beyond noise. Sharding wins only in the saturated write benchmark.
7. **Per-transition queueing starves the learner through the shared GIL.** Moving the collector thread to its own process raises updates/s by 33.56× [31.32, 35.95].
8. **Actors can be SIGKILLed at any instruction.** In 800 random kills, 308 abandoned a held lock; all were recovered with no torn row. Production resumes 77 ms after the kill, or 8.9 ms with a warm standby.

Brackets are 95% percentile-bootstrap intervals over seeds. Ratios resample runs paired by seed block.

## Setup

`Linux-6.8.0-149-generic-aarch64-with-glibc2.35`, 4 vCPUs, inside a virtual machine on an Apple-silicon Mac. Python 3.10.12, NumPy 2.2.6, PyTorch 2.14.1+cu130 on CPU, one OpenMP thread. Each run is a separate process; configurations are shuffled within seed blocks. *Pipeline time* runs from the end of warm-up (512 committed rows) until both the learner budget and the environment budget are complete, excluding evaluation.

`time.sleep(0.0002)` took 0.30 or 0.35 ms depending on the host's timer state, which changed between suites. It was constant within `strict`. Compare configurations inside a suite, not absolute times across suites.

## 1. A benchmark that hid every improvement

10,000 environment steps, 1,000 updates, 4 Actors, 10 seeds.

![Learner time breakdown](results/critical_path.png)

| Actor sleep | Replay | Adam layout | Pipeline ms | Sampling ms | Clip + Adam ms | Learner idle ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.2 ms | Global lock | per-tensor | 926 [922, 931] | 22 [22, 23] | 217 [212, 222] | 237 [222, 251] |
| 0.2 ms | Global lock | flat | 926 [924, 927] | 21 [20, 21] | 114 [112, 116] | 379 [370, 386] |
| 0.2 ms | Python shards | per-tensor | 918 [916, 921] | 96 [95, 98] | 211 [208, 216] | 165 [151, 180] |
| 0.2 ms | Python shards | flat | 922 [920, 924] | 96 [94, 99] | 120 [116, 124] | 284 [263, 300] |
| 0.2 ms | C++ shards | per-tensor | 922 [920, 925] | 43 [42, 43] | 209 [206, 212] | 236 [225, 244] |
| 0.2 ms | C++ shards | flat | 927 [925, 930] | 42 [41, 43] | 116 [114, 118] | 353 [344, 361] |
| 0.0 ms | Global lock | per-tensor | 617 [592, 650] | 21 [20, 22] | 192 [183, 203] | 0 [0, 0] |
| 0.0 ms | Global lock | flat | 504 [491, 518] | 19 [18, 20] | 103 [101, 106] | 0 [0, 0] |
| 0.0 ms | Python shards | per-tensor | 682 [666, 702] | 91 [88, 95] | 190 [184, 197] | 0 [0, 0] |
| 0.0 ms | Python shards | flat | 569 [554, 589] | 87 [85, 90] | 105 [102, 108] | 0 [0, 0] |
| 0.0 ms | C++ shards | per-tensor | 615 [599, 631] | 39 [37, 40] | 183 [178, 189] | 0 [0, 0] |
| 0.0 ms | C++ shards | flat | 538 [516, 565] | 40 [38, 43] | 107 [102, 112] | 0 [0, 0] |

Learner phases are consecutive in one process, so they add up to its wall time. Actor times belong to other, overlapping processes and must not be added to them. Mean time per environment step inside an Actor (C++ shards):

| Actor sleep | Sleep µs | Environment µs | Inference µs | Budget lock µs | Row building µs | Replay insert µs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.2 ms | 353.4 | 15.4 | 7.7 | 5.4 | 4.7 | 2.0 |
| 0.0 ms | 0.5 | 8.8 | 2.3 | 5.8 | 3.2 | 1.1 |

With the sleep, an Actor spends 0.5% of a step writing to replay, including lock waiting. No change to the replay lock can speed up that workload.

CPU and memory: the learner process peaks at 658 MB resident memory (almost all of it PyTorch) and each Actor at 35 MB; the 10,000-row buffer is 1.2 MB.

The sleep was a design choice of the benchmark, not a property of reinforcement learning. The next section replaces it with real CPU work and varies it.

## 2. Bottleneck map

Three Actors and one learner share four vCPUs. Each environment step performs a fixed amount of extra CPU work, and the learner varies in network and batch size. All cells use 5,000 environment steps and 500 updates; 5 seeds. The baseline is Python shards with per-tensor Adam. The two right-hand panels apply one optimization at a time and measure the change in pipeline time.

![Bottleneck map](results/bottleneck_map.png)

| Learner | Env step µs | Baseline s | Predicted s | Learner idle % | C++ sampling | Flat parameters |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4.6k params, batch 64 | 8 | 0.32 | — | 0 | 1.07× [1.04, 1.10] | 1.19× [1.15, 1.23] |
| 4.6k params, batch 64 | 95 | 0.34 | — | 0 | 1.09× [1.07, 1.10] | 1.16× [1.12, 1.19] |
| 4.6k params, batch 64 | 302 | 0.46 | — | 24 | 1.00× [0.98, 1.01] | 0.99× [0.97, 1.01] |
| 4.6k params, batch 64 | 916 | 1.39 | — | 73 | 1.03× [1.01, 1.06] | 1.03× [1.01, 1.05] |
| 4.6k params, batch 64 | 3010 | 4.53 | — | 91 | 1.00× [0.97, 1.02] | 1.01× [1.00, 1.02] |
| 4.6k params, batch 1,024 | 9 | 0.87 | — | 0 | 1.47× [1.44, 1.49] | 1.08× [1.08, 1.09] |
| 4.6k params, batch 1,024 | 97 | 0.88 | 0.87 | 0 | 1.35× [1.25, 1.42] | 1.05× [1.04, 1.07] |
| 4.6k params, batch 1,024 | 306 | 0.93 | 0.87 | 0 | 1.41× [1.37, 1.44] | 1.07× [1.05, 1.09] |
| 4.6k params, batch 1,024 | 913 | 1.39 | 1.37 | 29 | 0.99× [0.94, 1.03] | 1.01× [1.00, 1.02] |
| 4.6k params, batch 1,024 | 3007 | 4.52 | 4.50 | 78 | 1.01× [1.00, 1.03] | 1.00× [1.00, 1.01] |
| 67.6k params, batch 64 | 8 | 0.57 | — | 0 | 1.06× [1.02, 1.09] | 1.09× [1.08, 1.10] |
| 67.6k params, batch 64 | 97 | 0.60 | 0.57 | 0 | 1.06× [1.03, 1.09] | 1.09× [1.07, 1.12] |
| 67.6k params, batch 64 | 302 | 0.63 | 0.57 | 0 | 1.02× [1.01, 1.03] | 1.06× [1.05, 1.07] |
| 67.6k params, batch 64 | 896 | 1.36 | 1.37 | 52 | 0.98× [0.96, 1.00] | 0.99× [0.98, 1.01] |
| 67.6k params, batch 64 | 2989 | 4.50 | 4.50 | 85 | 0.98× [0.96, 1.01] | 1.00× [0.97, 1.02] |
| 1.06M params, batch 64 | 9 | 4.47 | — | 0 | 1.00× [0.99, 1.01] | 0.98× [0.97, 0.98] |
| 1.06M params, batch 64 | 99 | 4.49 | 4.47 | 0 | 0.99× [0.95, 1.01] | 0.97× [0.96, 0.98] |
| 1.06M params, batch 64 | 308 | 4.55 | 4.47 | 0 | 1.01× [1.01, 1.01] | 0.98× [0.96, 0.99] |
| 1.06M params, batch 64 | 922 | 4.68 | 4.47 | 0 | 0.99× [0.97, 1.00] | 0.99× [0.98, 1.00] |
| 1.06M params, batch 64 | 3042 | 5.10 | 4.50 | 0 | 1.00× [0.99, 1.01] | 0.97× [0.96, 0.98] |

When Actors are critical, both optimizations change pipeline time by at most 3%, however large their local gain. C++ sampling matters when the batch is large and the simulator is cheap. The flat layout matters when the network is small; at 1.06M parameters its arithmetic dominates dispatch and the change is slightly harmful.

**Prediction.** For E environment steps, U updates and N Actors, each on its own core:

    pipeline time ≈ max(E × environment step time / N, U × learner update time)

The learner time comes from the first column of each row and the step time from the first learner, so the listed predictions use no measurement of the cell itself. They hold while every process has a core; the largest error occurs where both terms are nearly equal.

### A real environment

`Acrobot-v1` integrates an ODE at every step. No sleep or extra work is added: 3 Actors, 10,000 steps, 1,000 updates, 10 seeds.

| Replay | Adam layout | Pipeline ms | Speedup |
| --- | ---: | ---: | ---: |
| Python shards | per-tensor | 651 [644, 657] | 1.00× [1.00, 1.00] |
| C++ shards | per-tensor | 618 [597, 649] | 1.05× [1.01, 1.09] |
| Python shards | flat | 556 [549, 562] | 1.17× [1.15, 1.19] |
| C++ shards | flat | 502 [492, 513] | 1.30× [1.27, 1.32] |

The step costs about 40 µs, so the learner is critical and both optimizations are visible. This run measures time only: 1,000 updates are too few to learn Acrobot.

## 3. Optimizing the learner

Forward and backward passes dominate, but clipping and Adam were the next largest cost. The network has 4,610 parameters in six tensors, so that time is mostly per-tensor dispatch. `flat.py` aliases all parameters and gradients to one contiguous tensor. The Adam arithmetic is unchanged: a test checks 200 updates for bitwise equality. When clipping is active, the total norm can differ by floating-point rounding.

10,000 updates, 60,000 environment steps, 10 seeds:

| Replay | Adam layout | Pipeline s | Flat vs per-tensor | Reached 195 | Median s to target | Median env steps to target | Mean reward over training |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Global lock | per-tensor | 6.42 [6.14, 6.76] | — | 10/10 | 1.01 | 14,067 | 174 [163, 186] |
| Global lock | flat | 5.14 [5.09, 5.19] | -19.9% [-23.7, -16.6] | 10/10 | 0.81 | 11,534 | 176 [166, 185] |
| Python shards | per-tensor | 6.95 [6.84, 7.08] | — | 10/10 | 0.94 | 11,790 | 177 [167, 186] |
| Python shards | flat | 5.85 [5.79, 5.93] | -15.7% [-17.1, -14.5] | 10/10 | 0.94 | 13,020 | 176 [162, 191] |
| C++ shards | per-tensor | 6.39 [6.33, 6.45] | — | 10/10 | 0.71 | 9,546 | 169 [157, 181] |
| C++ shards | flat | 5.41 [5.36, 5.46] | -15.4% [-16.7, -14.0] | 10/10 | 0.74 | 10,046 | 170 [162, 182] |

Learning quality shows no detectable difference between implementations. The target is checked only every 500 updates with five episodes, so time-to-target is coarse. Rewards peak early and then fall, a known DQN instability that this project does not address.

## 4. Sampler microbenchmark versus training

![Pipeline time by learner batch](results/learner_batch.png)

| Learner batch | Global lock s | Python shards s | C++ shards s | C++ speedup, end to end |
| --- | ---: | ---: | ---: | ---: |
| 64 | 0.80 [0.80, 0.80] | 0.80 [0.79, 0.81] | 0.80 [0.80, 0.82] | 1.00× [0.97, 1.01] |
| 256 | 0.80 [0.80, 0.80] | 0.86 [0.85, 0.88] | 0.80 [0.80, 0.80] | 1.08× [1.06, 1.10] |
| 1024 | 1.16 [1.15, 1.18] | 1.74 [1.71, 1.78] | 1.22 [1.20, 1.26] | 1.42× [1.38, 1.46] |

Isolated sampler, no writers, 4 shards, 15-double rows:

| Batch | Python rows/s | C++ rows/s | Sampler speedup |
| --- | ---: | ---: | ---: |
| 32 | 659,002 [648,614, 668,172] | 1,575,775 [1,560,123, 1,590,966] | 2.39× [2.36, 2.43] |
| 64 | 981,527 [968,513, 991,938] | 2,940,924 [2,869,397, 2,999,431] | 3.00× [2.91, 3.09] |
| 256 | 1,569,133 [1,535,989, 1,593,610] | 9,506,381 [9,413,027, 9,581,652] | 6.06× [5.93, 6.21] |
| 1024 | 1,795,818 [1,771,512, 1,815,713] | 20,805,632 [20,376,281, 21,091,235] | 11.59× [11.26, 11.86] |

The gap between these two tables is the difference between a microbenchmark and a system result.

## 5. Why more Actors do not mean faster training

Actors run without sleep; the learner performs 4,000 updates; 5 seeds.

![Actor scaling](results/scaling.png)

| Transport | Actors | Env steps/s | Updates/s | Final reward |
| --- | ---: | ---: | ---: | ---: |
| Global lock | 1 | 61,867 [60,785, 63,068] | 2,071 [2,038, 2,108] | 251 [214, 299] |
| Global lock | 2 | 112,025 [108,890, 115,341] | 1,847 [1,808, 1,894] | 193 [167, 215] |
| Global lock | 4 | 156,657 [142,395, 169,999] | 1,354 [1,262, 1,446] | 127 [112, 141] |
| Global lock | 8 | 177,728 [173,457, 181,303] | 913 [861, 968] | 124 [103, 147] |
| C++ shards | 1 | 61,602 [58,197, 63,655] | 2,069 [2,020, 2,111] | 254 [244, 263] |
| C++ shards | 2 | 114,968 [111,856, 117,223] | 1,849 [1,788, 1,904] | 183 [141, 231] |
| C++ shards | 4 | 157,742 [136,304, 177,018] | 1,264 [1,088, 1,423] | 132 [118, 146] |
| C++ shards | 8 | 165,322 [157,603, 173,041] | 822 [789, 857] | 132 [126, 141] |
| Queue, batched | 1 | 43,402 [42,226, 44,297] | 1,569 [1,525, 1,602] | 230 [191, 260] |
| Queue, batched | 2 | 99,002 [96,433, 101,417] | 1,599 [1,527, 1,657] | 198 [177, 223] |
| Queue, batched | 4 | 145,956 [140,061, 151,851] | 1,067 [995, 1,115] | 156 [140, 171] |
| Queue, batched | 8 | 144,374 [139,047, 149,929] | 749 [699, 802] | 158 [121, 211] |
| Queue, 1 row/message | 1 | 27,018 [24,822, 28,657] | 424 [387, 457] | 173 [150, 200] |
| Queue, 1 row/message | 2 | 42,414 [41,919, 42,808] | 135 [125, 149] | 150 [133, 168] |
| Queue, 1 row/message | 4 | 39,140 [34,078, 43,573] | 60 [50, 69] | 141 [114, 168] |
| Queue, 1 row/message | 8 | 39,196 [38,701, 39,674] | 62 [58, 64] | 106 [63, 135] |

Actors and the learner compete for 4 vCPUs. Environment throughput flattens at the core count while learner updates keep falling. Extra data did not help at a fixed number of updates: rewards tend to be lower with more Actors, although five seeds and noisy evaluation make this suggestive only.

### The queue collapse

With one transition per message the learner becomes tens of times slower, although it waits only about 1 ms in total for the replay lock. The collector is a thread in the learner process. Three variants separate the explanations:

| Variant | Queue updates/s | Queue compute µs/update | Batched updates/s |
| --- | ---: | ---: | ---: |
| Collector thread (production) | 48 [46, 49] | 20,909 [20,386, 21,429] | 1,331 [1,258, 1,394] |
| Thread, GIL switch interval ÷100 | 48 [47, 50] | 20,541 [20,104, 21,010] | 1,327 [1,239, 1,415] |
| Collector in its own process | 1,600 [1,527, 1,683] | 581 [555, 612] | 1,499 [1,370, 1,595] |

A separate process removes the collapse, so sharing an interpreter is the cause, not CPU shortage or replay locking. Shortening the switch interval does not help. A plausible reason is that every PyTorch call releases the GIL and must then compete with a thread that re-acquires it constantly, but the exact scheduling was not traced. Batching reduces the number of hand-offs and avoids most of the problem.

Pickling itself is cheap. Cost per row of one pickle round trip versus one insert into shared memory:

| Row width (doubles) | Rows per message | Pickle µs/row | Insert µs/row |
| --- | ---: | ---: | ---: |
| 15 | 1 | 4.81 [4.48, 5.36] | 4.51 [4.38, 4.68] |
| 15 | 32 | 0.14 [0.14, 0.15] | 0.14 [0.14, 0.14] |
| 512 | 1 | 4.72 [4.59, 4.89] | 4.89 [4.74, 5.11] |
| 512 | 32 | 0.35 [0.35, 0.36] | 0.34 [0.33, 0.34] |

This excludes pipe transfer and wake-ups. It shows that batching matters more than avoiding pickle.

## 6. Lock contention

Writers insert 20,000 records of 4 KiB each with no other work; 10 repetitions.

![Contention](results/contention.png)

| Writers | Global records/s | Sharded records/s | Sharded / global | Global wait/wall | Sharded wait/wall |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 276,452 [272,484, 279,990] | 263,832 [259,801, 267,211] | 0.95× [0.93, 0.97] | 0.10 | 0.11 |
| 2 | 539,938 [533,549, 545,373] | 512,544 [506,782, 516,821] | 0.95× [0.93, 0.96] | 0.15 | 0.15 |
| 4 | 671,946 [640,035, 704,437] | 732,981 [700,943, 756,838] | 1.09× [1.03, 1.16] | 1.56 | 0.16 |
| 8 | 722,651 [705,345, 735,263] | 845,808 [811,891, 871,192] | 1.17× [1.12, 1.22] | 4.95 | 0.72 |

The clock starts once every writer is ready. Including process start-up, an easy mistake in this kind of benchmark, would shrink the 8-writer advantage from 1.17× [1.12, 1.22] to 1.09× [1.04, 1.15]. Removing most lock waiting buys little: on 4 vCPUs, runnable writers then wait for a core instead of a lock.

## 7. Data volume, buffer size and freshness

C++ shards, 10,000 updates, 10 seeds.

| Varied factor | Pipeline s | Reached 195 | Mean reward over training | Final reward |
| --- | ---: | ---: | ---: | ---: |
| Environment steps 10,000 | 4.95 [4.76, 5.21] | 10/10 | 151 [138, 166] | 90 [73, 108] |
| Environment steps 30,000 | 5.03 [4.92, 5.15] | 10/10 | 167 [158, 176] | 168 [120, 247] |
| Environment steps 60,000 | 5.38 [5.28, 5.50] | 10/10 | 162 [153, 171] | 135 [120, 151] |
| Environment steps 120,000 | 8.53 [8.39, 8.66] | 10/10 | 168 [156, 180] | 142 [124, 164] |
| Replay capacity 2,000 | 5.29 [5.23, 5.36] | 9/10 | 146 [130, 162] | 145 [108, 179] |
| Replay capacity 10,000 | 5.31 [5.24, 5.38] | 10/10 | 187 [165, 210] | 171 [141, 210] |
| Replay capacity 60,000 | 5.31 [5.23, 5.38] | 10/10 | 173 [164, 181] | 134 [119, 153] |

Freshness is measured with continuous production, because no fresh data exists after a finite budget is used up. Lag is averaged over all sampled batches:

| Sampling | Mean policy lag (updates) | Rows within limit | Sampling time s | Mean reward over training |
| --- | ---: | ---: | ---: | ---: |
| Uniform, 60k buffer | 2,176 [2,102, 2,256] | — | 0.47 [0.46, 0.47] | 199 [185, 213] |
| Lag ≤ 3,000 filter | 1,307 [1,303, 1,312] | 100 [100, 100]% | 0.82 [0.77, 0.89] | 187 [170, 205] |
| Lag ≤ 1,000 filter | 644 [613, 669] | 82 [79, 85]% | 1.01 [0.96, 1.10] | 173 [152, 193] |
| Uniform, 10k buffer | 554 [512, 593] | — | 0.49 [0.46, 0.52] | 172 [150, 197] |

A smaller buffer lowers policy lag as much as the strict filter at about half the sampling cost. Fresher data did not improve reward in this task.

## 8. Failure and recovery

One of four Actors fails at learner step 1,000; 10 seeds. *Safe* means the Actor exits between replay operations; *SIGKILL* arrives at an arbitrary instruction.

| Replay | Failure | Detection ms | Repair ms | `start()` call ms | Failure to first new row ms | Lost steps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Global lock | safe | 3.1 [1.1, 6.3] | 0.3 [0.1, 0.6] | 2.8 [1.1, 5.1] | 96 [76, 125] | 0.0 [0.0, 0.0] |
| Global lock | sigkill | 1.3 [0.9, 1.9] | 0.2 [0.1, 0.3] | 1.4 [1.0, 1.9] | 78 [73, 84] | 4.3 [2.2, 6.6] |
| C++ shards | safe | 1.6 [0.9, 2.4] | 0.3 [0.1, 0.5] | 1.8 [1.3, 2.4] | 85 [79, 92] | 0.0 [0.0, 0.0] |
| C++ shards | sigkill | 1.1 [0.9, 1.3] | 0.1 [0.1, 0.2] | 1.7 [1.2, 2.3] | 77 [72, 83] | 6.5 [4.1, 9.0] |

The `start()` call is not the recovery time. The interval that matters, from the failure to the first row committed by the replacement, is 46 times longer because a new interpreter must start. Commit rate falls to 76% of normal in the first 50 ms and is back to 100% after 100 ms.

Lost steps were executed but still in the Actor's local batch. They are refunded to the budget, so all 40 runs still committed exactly 30,000 rows. A restarted Actor uses a new random stream; reusing the old one would replay transitions that are already stored. A test requires zero duplicates.

### Warm standby

Almost all of the recovery time is interpreter start-up and imports. With `--standby 1`, an idle process that has finished importing waits on a pipe and takes over the failed Actor. The supervisor then starts a new standby. C++ shards, SIGKILL, 10 seeds:

![Throughput recovery](results/recovery.png)

| Replacement | Failure to first new row ms | Hand-over call ms | Pipeline s |
| --- | ---: | ---: | ---: |
| Cold start | 77.2 [74.1, 80.0] | 0.98 [0.90, 1.06] | 2.91 [2.90, 2.91] |
| Warm standby | 8.9 [8.3, 9.7] | 0.15 [0.12, 0.18] | 2.90 [2.88, 2.92] |

The standby costs one idle process of about 35 MB. Total pipeline time is unchanged in this benchmark: a single short outage of one Actor in four is small either way. If the standby has died, recovery falls back to a cold start.

### Killing processes that hold a lock

Training rarely holds a lock, and none of the 20 SIGKILLs above hit one. The stress test kills writers that do nothing but insert while a reader checks every row:

| Replay | SIGKILLs | Abandoned locks recovered | Rows checked | Torn rows | Counter errors |
| --- | ---: | ---: | ---: | ---: | ---: |
| Global | 400 | 116 | 18,365,696 | 0 | 0 |
| Sharded | 400 | 192 | 13,159,808 | 0 | 0 |

### Checkpoints and learner failure

| Replay rows | File MB | Time per checkpoint ms | SIGKILL to ready learner s |
| --- | ---: | ---: | ---: |
| 10,000 | 1.3 | 3.4 [3.1, 3.8] | 1.30 [1.20, 1.39] |
| 50,000 | 5.9 | 8.6 [7.4, 9.6] | 1.30 [1.13, 1.52] |
| 200,000 | 23.1 | 43.1 [35.4, 50.8] | 1.43 [1.39, 1.46] |

Each run writes 11 checkpoints. Cost grows with replay size because the whole buffer is written synchronously. Learner recovery covers relaunch, imports, restore and warm-up, and is dominated by importing PyTorch; 5 seeds. Work after the last checkpoint is lost. Actors exit on their own when the learner disappears.

## Limitations

- One host, small fully connected networks and two simple environments. Added environment cost is a CPU loop, not a real simulator, and there is no batched inference or accelerator.
- The suites `bottleneck_map`, `acrobot` and `standby` were run a day after the others, on the same host.
- Four vCPUs in a virtual machine: runs with 8 Actors are oversubscribed.
- Evaluation rewards are noisy, and many comparisons were made without correction for multiple testing. Intervals from 5 seeds are rough.
- Actors keep producing while the learner evaluates, but pipeline time excludes evaluation. This affects the runs that evaluate every 500 updates.
- SIGKILL recovery covers Actors using shared memory. `multiprocessing.Queue` has internal locks that cannot be repaired. If the holder died before recording its pid, the lock is declared abandoned after 0.5 s without a visible owner, which is a heuristic.
- Not claimed: multi-node training, lock-free replay, exactly-once delivery, production-grade fault tolerance, accelerator performance.

## Reproduce

```bash
bash run_experiments.sh   # about 110 minutes; interrupted runs resume
```

Raw data, seeds, configurations and environment details are in `results/`.
