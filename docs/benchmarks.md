# Continuous control benchmarks

## Pendulum-v1 benchmark

Each agent trained from scratch for 100,000 environment steps with its default
settings and training seed 0. Deterministic evaluations used the same ten
reset seeds (100–109) before and after training. Higher returns are better.

| Agent | Initial mean | Final mean ± episode SD | Seconds | Steps/s |
| --- | ---: | ---: | ---: | ---: |
| ICNN | -1303.4 | -172.2 ± 58.1 | 166.00 | 602 |
| Q3C | -1234.9 | -173.2 ± 68.2 | 106.39 | 940 |
| NAF | -1378.6 | -184.5 ± 72.0 | 55.69 | 1796 |
| RBFDQN | -1343.1 | -331.9 ± 123.8 | 61.07 | 1637 |

ICNN and Q3C finished within one return point. The standard deviations describe
variation across episodes. A single training seed cannot establish a reliable
ranking across runs. NAF had the highest training throughput.

Runs were sequential on an Intel Core i5-10300H using JAX on CPU. Timing covers
`learn()`, including update compilation and TensorBoard logging, and excludes
evaluation and checkpoint I/O. Each checkpoint restored at step 100,000 and
reproduced all ten final returns exactly. Local checkpoints, TensorBoard logs
and per-episode JSON results are under `runs/pendulum-100k/`.

To repeat the training settings, run
`uv run python benchmarks/pendulum.py --algo ICNN --steps 100000 --seed 0`
with each agent name above. The CLI uses its standard output paths under
`runs/`, so preserve existing checkpoints there before rerunning.

## MountainCarContinuous-v0 benchmark

Each agent started from scratch with its default configuration and seed 0.
Runs used the same 100,000-step budget, CPU, timing boundaries and deterministic
evaluation seeds (100–109) as Pendulum. All four agents started with zero
successes. The final return shows the mean and population standard deviation
across ten episodes. Goal counts and mean episode lengths refer to final
evaluation. The training column counts positive returns among completed
training episodes, including exploration.

| Agent | Initial mean | Final mean ± episode SD | Goals | Mean steps | Positive training episodes | Seconds | Steps/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ICNN | -0.8949 | 94.96 ± 0.9496 | 10/10 | 82.5 | 474/509 | 171.91 | 582 |
| Q3C | -0.1932 | -8.089e-06 ± 9.639e-10 | 0/10 | 999.0 | 0/100 | 99.12 | 1009 |
| NAF | -0.06327 | -5.976e-05 ± 0 | 0/10 | 999.0 | 0/100 | 61.76 | 1619 |
| RBFDQN | -1.064 | -0.3315 ± 2.939e-05 | 0/10 | 999.0 | 0/100 | 61.28 | 1632 |

ICNN reached the goal in all ten evaluation episodes. The other agents
timed out after 999 steps in every episode. The environment awards 100
for reaching the goal and subtracts 0.1 times the squared action at each
step. Near-zero returns therefore reflect low effort without reaching
the goal. These findings cover one training seed per agent.

All four checkpoints restored at step 100,000 and reproduced each final
episode's return, length and end flags exactly. Local artifacts are under
`runs/mountaincar-100k/`. To repeat the settings, add
`--env MountainCarContinuous-v0` to the command above. The standard CLI
checkpoint names can overlap across environments.

## Implementation audit

The tables above preserve the original zero-bias Q3C results. See the
[replay and initialization audit](mountaincar-audit.md) for the 100k
reruns, counts of goal transitions, and tests of episode boundaries.

## Q3C exploration on MountainCarContinuous-v0

Run `uv run python benchmarks/q3c_exploration.py` to reproduce the six
100,000-step runs with training seed 0 and the generator output bias fix.
The first 1,000 steps use uniform random actions. After warmup, Gaussian
noise of standard deviation σ is added to the greedy action before clipping
to [−1, 1]. Target smoothing noise stays at 0.2. The persistent variant
holds only the perturbation for 40 steps, resetting it on episode boundaries.
It draws fewer random numbers from the shared exploration and replay RNG,
so minibatch indices can differ. Checkpoints are in `runs/q3c-exploration/`.

Training goals count terminations in replay. First goal uses one-based
environment steps. Evaluation disables noise and uses seeds 100–109.
Returns show mean ± population SD across these ten episodes.

| σ | Noise duration (steps) | First goal | Training goals | Max training position | Eval goals | Eval return |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.1 | 1 | — | 0 | −0.20333 | 0/10 | −1.026e−5 ± 1.69e−21 |
| 0.2 | 1 | — | 0 | −0.20333 | 0/10 | −1.476e−4 ± 0 |
| 0.3 | 1 | — | 0 | −0.04320 | 0/10 | −2.978e−5 ± 0 |
| 0.5 | 1 | — | 0 | 0.32347 | 0/10 | −3.149e−7 ± 0 |
| 1.0 | 1 | 40,944 | 41 | 0.48938 | 0/10 | −4.102 ± 1.626 |
| 0.5 | 40 | 2,756 | 41 | 0.48580 | 0/10 | −15.118 ± 0.316 |

Persistent noise produced the earliest goal in this seed. Neither of the
two runs with goal experience reached the goal during final evaluation.
Near-zero returns represent low action costs on unsuccessful episodes.
These results provide no evidence for changing the default σ of 0.1.

## NAF variants on two environments

[Benchmark script](../benchmarks/naf_control.py) · [All 160 evaluation episodes](naf-episodes.csv) · [Critic definitions](naf-icnn.md)

Each of the eight runs started from scratch with training seed 0 and ran
for 100,000 steps. The tables give deterministic returns over reset seeds
100–109 before and after training. SD measures variation across the ten
episodes. A single training seed cannot establish a ranking across runs.

### Pendulum-v1

| Variant | Initial mean | Final mean ± SD | Seconds | Steps/s |
| --- | ---: | ---: | ---: | ---: |
| NAF | -1378.64 | -184.50 ± 71.98 | 60.92 | 1641 |
| BNAF | -1479.09 | -187.68 ± 68.77 | 63.38 | 1578 |
| RB-BNAF | -1479.09 | -167.45 ± 72.00 | 54.88 | 1822 |
| GB-BNAF | -1598.26 | -402.55 ± 94.26 | 46.24 | 2163 |

RB-BNAF had the highest final mean and GB-BNAF trained fastest. Every
evaluation lasted 200 steps. The normalized control settings were dt = 0.05,
r = 0.08 and g = (0, 0, 6)ᵀ.

### MountainCarContinuous-v0

| Variant | Initial mean | Final mean ± SD | Goals | Seconds | Steps/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| NAF | -0.06327 | -5.976e-5 ± 0 | 0/10 | 60.05 | 1665 |
| BNAF | -0.30723 | -1.358e-6 ± 0 | 0/10 | 62.51 | 1600 |
| RB-BNAF | -0.30723 | -1.295e-7 ± 0 | 0/10 | 53.54 | 1868 |
| GB-BNAF | -6.914e-5 | -1.420e-10 ± 0 | 0/10 | 39.51 | 2531 |

All 40 final episodes timed out after 999 steps. The near-zero returns
indicate minimal control effort. Each run logged 100 completed training
episodes and zero positive training returns. We used dt = 1 and r = 0.1
for the per-step action penalty. GB-BNAF uses g = (0.0015, 0.0015)ᵀ as
a local approximation because the velocity increment also changes position
in the same step. This ignores clipping and wall collisions.

### Reproduction

Run the following with a fresh output directory.

```sh
uv run python benchmarks/naf_control.py --steps 100000 --seed 0 --out runs/naf-repeat
```

Runs were sequential on an Intel Core i5-10300H with JAX 0.12.2 on CPU
and Gymnasium 1.4.0. Timing includes warmup, update compilation, interaction,
TensorBoard logging and synchronization inside `learn`. Evaluation and
checkpoint I/O are excluded. All logged losses were finite. Restoring each
checkpoint reproduced the step count and all ten final returns, lengths and
end flags exactly. The original local artifacts are under
`runs/naf-comparison/<environment>-<variant>/` with `results.json`,
`model.smq` and the `NAF/` TensorBoard logs.
