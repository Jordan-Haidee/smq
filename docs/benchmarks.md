# Pendulum-v1 benchmark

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
