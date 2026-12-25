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
