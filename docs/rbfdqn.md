# RBF-DQN

The implementation follows Eq. (5) and Algorithm 1 of
`references/RBF-DQN/paper.pdf` and the Net class in
`references/RBF-DQN/code/RBFDQN.py`.

```python
from smq import RBFDQN

model = RBFDQN(env="Pendulum-v1", seed=0, num_centroids=10, beta=5.0)
model.learn(50_000)
model.save("rbfdqn.smq")
model.env.close()
```

## Q function and search

For B observations of shape (B, D), two independent ReLU networks in
[policies.py](../src/smq/rbfdqn/policies.py) produce N scalar values
(B, N) and tanh centers (B, N, A). SMQ uses two 64-unit hidden layers
per network by default. The source uses three value layers and one or
two location layers with optional dropout. SMQ omits dropout so prediction
and backup use the same deterministic function.

For each action u, Eq. (5) gives Q as a weighted sum of values with
weights softmax(-beta * distance(u, center)) over centers. Larger beta
emphasizes closer centers. The source smooths single-action distances
but uses exact pairwise distances for search. Here both paths use
sqrt(sum(delta²) + 1e-7) for consistent scoring and finite gradients
at a center. The batched softmax handles large logit differences.

The greedy policy evaluates all N centers against all N basis functions
(B, N, N weights) and gathers the highest-scoring center per observation.
The target uses the same scores reduced to shape (B,). This search is
exact over the candidate set and approximate over continuous actions.

Gymnasium observations and actions must be floating-point Box vectors.
Action bounds must be finite. The source assumes one symmetric scale.
SMQ computes distances in normalized coordinates and maps each action
dimension from [-1, 1] to its own bounds. For symmetric bounds of ±L,
multiply the source beta by L to preserve its distance scale.

## Training

Algorithm 1 uses epsilon-greedy exploration and groups updates after
episodes. The source also supports Gaussian noise. SMQ samples uniformly
for 1,000 steps then adds Gaussian noise during collection and updates
after each step to reuse the common replay loop. Rewards remain unclipped
to preserve the environment objective. The source clips them.

Following the source's MSE implementation of the paper's TD update,
[make_update](../src/smq/algorithms/q_learning.py) freezes the target
r + gamma * (1 - terminated) * max Q_target(next observation), clips
the gradient norm, applies Adam, then moves target parameters toward
the updated online parameters with tau = 0.005. Both Gymnasium flags
end an episode. Truncation alone retains the final observation for
bootstrapping. JAX scans successive minibatches inside the compiled update.

Tests compare search to an independent NumPy example where the highest
raw value loses, differentiate at a center, check both episode endings
and target averaging, and resume Pendulum training from a checkpoint.

## Pendulum-v1 benchmark

Run `uv run python benchmarks/pendulum.py --algo RBFDQN --steps 50000 --seed 0`
and repeat with seeds 1 and 2. Use `--env` to override Pendulum-v1.
Each row reports deterministic return mean ± population standard deviation
over reset seeds 100–109 before and after training. Timing covers learn(),
including update compilation, environment interaction and logging, excluding
evaluation and saving. Hardware was an Intel Core i5-10300H with JAX on CPU.

| Training seed | Before | After | Seconds | Steps/s |
| --- | ---: | ---: | ---: | ---: |
| 0 | -1343.1 ± 205.7 | -272.1 ± 137.5 | 30.60 | 1634 |
| 1 | -1364.2 ± 273.6 | -468.0 ± 102.0 | 36.57 | 1367 |
| 2 | -1380.6 ± 469.7 | -437.5 ± 118.6 | 40.48 | 1235 |

Mean return across training seeds improved from -1362.6 to -392.5.
Some runs overlapped with tests, so throughput reflects variable CPU load.

See the [100,000-step Pendulum-v1 comparison](benchmarks.md) for results across all four agents.
