# NAF and ICNN

Both agents support nonempty floating-point vector Box observations and actions.
Actions need finite, strictly ordered bounds on each axis. The shared
[environment loop](../src/smq/algorithms/off_policy_algorithm.py) maps normalized actions
to those bounds and adds clipped Gaussian exploration in normalized units.
Pass an environment ID or instance as `env`. The default is Pendulum-v1.

## NAF

Gu et al., *Continuous Deep Q-Learning with Model-based Acceleration*
(`references/NAF/paper.pdf`, Algorithm 1). The baseline implementation is
in `references/ICNN/code/RL/src/naf.py` and `naf_nets_dm.py`.
We implement the model-free algorithm without imagination rollouts.

In [NAF policy](../src/smq/naf/policies.py), three independent ReLU MLPs take
observations [B,D] and emit V [B,1], tanh mean [B,M] and raw factors [B,M²].
Like the code, we discard the upper triangle. We clamp log diagonals to
[-5,3] before exponentiation to limit overflow and keep L nonsingular.
For row actions, `q_value` computes V − ½‖(a − μ)L‖², giving precision LLᵀ.
Thus `action` returns μ and `maximum` needs only V. The reference averages
only V. We store a full target as in Algorithm 1, with identical dependence
on V for the backup. We omit optional batch normalization.

## ICNN

Amos et al., *Input Convex Neural Networks* (`references/ICNN/paper.pdf`,
PICNN construction and section 6.4), and `references/ICNN/code/RL/src/icnn.py`.

[ICNN policy](../src/smq/icnn/policies.py) implements a simplified PICNN.
Each layer adds a state offset, a state-gated affine action transform
and, after the first layer, a nonnegative projection of the previous
convex features [B,H]. We omit the reference's extra hidden-feature gate
and use smooth convex nondecreasing softplus in place of leaky ReLU.
The last layer is linear. Its scalar energy is convex in the action.
Following the reference Adam branch, `q_value` adds summed binary entropy
to negative energy for both prediction and backup. We use p = 0.5 + 0.49999a
to avoid log zero. This changes the unregularized objective in Eq. 16.

For M=1, `action` bisects the decreasing derivative on [-1,1] for up to
24 iterations (float32 precision). For M>1, projected Optax Adam starts at zero
and retains the best iterate per sample. Its default 24 steps are approximate.
Optax adds epsilon after bias correction, so very small gradients can yield slightly different actions from the original solver.
Set `solver_steps` to adjust the budget. We omit the optional bundle solver.

## Updates and validation

[Shared update](../src/smq/algorithms/q_learning.py) scans minibatches in a JIT.
The frozen label [B] is reward plus discounted target maximum unless
terminated. Truncation alone keeps the final observation for bootstrapping.
We minimize squared TD error with global gradient norm clipping instead
of the ICNN code's unit TD clipping. Each step runs Optax Adam, projects ICNN
hidden-to-hidden and hidden-to-output weights to nonnegative values, then
averages updated parameters into the target. This makes the ordering
explicit where the ICNN graph fetches multiple updates together.

Tests compare greedy values against dense grids, check NAF's analytic
maximum, ICNN concavity and projection, gradients, terminal masks, target
averaging, Gymnasium rollouts and checkpoint round trips.

## Pendulum-v1 benchmark

```sh
uv run python benchmarks/pendulum.py --algo NAF --steps 20000
uv run python benchmarks/pendulum.py --algo ICNN --steps 20000
```

Use `--env` and `--seed` for other tasks and training seeds.
Checkpoints are saved under `runs/<algorithm>-<seed>.smq` for these agents.
Intel Core i5-10300H, JAX CPU, training seed 0. Each return is the mean
± population standard deviation over ten deterministic episodes starting
with seeds 100–109. Timing covers learn including warmup, update compilation,
logging and synchronization. Evaluation and saving are excluded.

| Agent | Initial return | Final return | Seconds | Environment steps/s |
| --- | ---: | ---: | ---: | ---: |
| NAF | −1378.6 ± 240.8 | −167.7 ± 73.0 | 11.21 | 1784 |
| ICNN | −1303.4 ± 280.7 | −164.0 ± 68.5 | 32.35 | 618 |

One training seed cannot establish a performance ranking across runs.

See the [100,000-step Pendulum-v1 comparison](benchmarks.md) for results across all four agents.
