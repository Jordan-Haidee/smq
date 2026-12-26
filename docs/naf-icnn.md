# NAF and ICNN

Both agents support nonempty floating-point vector Box observations and actions.
Actions need finite, strictly ordered bounds on each axis. The shared
[environment loop](../src/smq/algorithms/off_policy_algorithm.py) maps normalized actions
to those bounds and adds clipped Gaussian exploration in normalized units.
Pass an environment ID or instance as `env`. The default is Pendulum-v1.

## NAF

Select the critic with the `variant` hyperparameter. All four use model-free
replay and the same value backup. The default preserves existing NAF checkpoints.

```python
from smq import NAF

model = NAF(variant="gb-bnaf", dt=0.05, r=0.08, g=((0.0,), (0.0,), (6.0,)))
model.learn(10_000)
```

The original algorithm follows Gu et al. (`references/NAF/paper.pdf`,
Algorithm 1). The bounded variants follow `references/NAF/paper2.pdf`,
Eqs. (18)-(21) and sections 5.1-5.3. The corresponding implementations are
in `references/NAF/code/models/q_models.py`, with training in `naf.py`.
See [policy functions](../src/smq/naf/policies.py) for the JAX implementation.

| variant | Learned ReLU networks | Vertex z | Quadratic coefficient P |
| --- | --- | --- | --- |
| `naf` | V, mean, factor | tanh mean | LLᵀ / 2 |
| `bnaf` | V, vertex, diagonal factor | unrestricted mean | diag(exp(2 log L)) / 2 |
| `rb-bnaf` | V, vertex | unrestricted mean | dt r I |
| `gb-bnaf` | V | ∇V g / (2r) in row notation | dt r I |

For observations [B,D] and normalized actions [B,M], `action` clips z to
μ in [-1,1] and `maximum` returns V [B]. With d(a) = (a-z)ᵀP(a-z),
`q_value` returns V - d(a) + d(μ). The bounded branches factor the difference
of squares to avoid subtracting two large values. Original NAF uses an
M² output reshaped to a lower triangular factor with positive diagonal.
We clamp learned log diagonals to [-5,3]. For BNAF we emit M diagonal entries.
The source uses a full factor even when clipping coordinates independently.
With off-diagonal terms that clip can fail Eq. (19). The diagonal restriction
keeps the exact maximum for vector boxes and matches the scalar factor.

### Control coefficients

Use the normalized coordinates of replay throughout. The source's
`linear_transformations.py` rescales μ while the bounded critic leaves z
unscaled, and GB inference can rescale twice. SMQ scales only at the environment
boundary. RB uses Eq. (21), where the source uses half of dt times beta.
Set r to beta/2 to reproduce that coefficient in the same coordinates.
GB takes the observation gradient and V in one pass, then detaches the
derived vertex as in the source. The source skips a leading time feature.
Use a zero row in g for time or other uncontrolled coordinates.

The supported model assumes constant positive scalar r and a constant
[D,M] input matrix g. Supply task-specific values when changing environments.
Pendulum-v1 has torque 2u, a per-step penalty 0.001(2u)² and a time step
of 0.05, giving dt r = 0.004. The continuous angular acceleration input
coefficient is 6 for u. The first two observation coordinates are cosine
and sine. This continuous-time approximation differs from the reference's
finite-horizon pendulum with terminal cost, dt 0.1 and physical r 0.01.

### Training choices and performance

`agent_generator.py`, `sequential_network.py` and `configs/pendulum/` use
256/128 hidden units, Xavier normal weights, 0.01 biases, Adam at 0.001,
batch 128, gamma 1 and tau 0.01. Bounded variants adopt that initialization.
Original NAF retains SMQ fan-in uniform weights and zero biases. All use
independent keys, SMQ widths 64/64, Adam at 0.001, batch 64, gamma 0.99,
tau 0.005 and global norm limit 10 by default. SMQ samples with replacement
after 1,000 warmup steps from a 200,000 transition buffer. The source samples
without replacement once a batch fits in its 10 million entry buffer.
SMQ uses fixed Gaussian noise (0.2) in place of the episode-decayed OU
process in `ou_noise.py` and `solver.py`. Both update Adam before target averaging.

Run `uv run python benchmarks/naf_variants.py` for a throughput check.
On an i5-10300H JAX CPU, seed 0, the first column measures 10,000 Pendulum-v1
steps including compilation and warmup. The second measures 64 synchronized-at-end
calls after compilation, each scanning 32 batches of 64 from a fixed device
buffer. The two timings measure different workloads. These single runs
do not measure policy quality.

| Variant | Environment steps/s | Minibatch updates/s |
| --- | ---: | ---: |
| naf | 1713 | 7586 |
| bnaf | 1006 | 3648 |
| rb-bnaf | 1554 | 9413 |
| gb-bnaf | 1482 | 13206 |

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
