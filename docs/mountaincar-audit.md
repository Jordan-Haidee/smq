# MountainCarContinuous implementation audit

## Episode boundaries

The shared collector resets after either flag. It saves the transition before
reset and stores only the termination bit needed by the Bellman update.
Both the Q3C update and the shared NAF, ICNN and RBF-DQN update use these rules.

| terminated | truncated | Reset | Label |
| --- | --- | --- | --- |
| false | false | no | r + γ V(next) |
| false | true | yes | r + γ V(final) |
| true | false | yes | r |
| true | true | yes | r |

[Regression tests](../tests/test_boundaries.py) exercise all four cases and
perturb the target network while holding the online model, batch and noise
fixed. Only the first two losses should change. The evaluation loop ends on
either flag and never constructs a training label.

A separate replay bug affected environments that mutate a shared observation
array inside step. Before the fix, all four agents stored current positions
[1, 2, 1, 1] instead of [0, 1, 0, 0] in the test. The collector now copies
the observation before stepping. Gymnasium's continuous_mountain_car.py
allocates a new array on each step, so this bug cannot explain that benchmark.

## Comparison with papers and source

- [Q3C](q3c.md), Algorithm 1 and references/Q3C/code/q3c/model/q3c.py.
  The source resolves the pseudocode's ambiguous state indices by selecting
  with target critic one at the next observation. SMQ matches its clipped
  noise, minimum of two scores, normalized gaps, inverse-distance repulsion,
  quadratic smoothing decay and pre-gradient target update. The reference
  policies.py builds standard linear layers. SMQ previously zeroed all
  biases. At zero input both generators then produced three identical
  actions, and the squared-distance gradient at coincidence was zero.
  Independent fan-in scaled biases now break this symmetry. This affects
  new models. Existing checkpoints restore their saved parameters.
- [NAF](naf-icnn.md), Algorithm 1. The local NAF directory contains the
  paper and supplement only. The available comparison is the baseline in
  references/ICNN/code/RL/src/naf.py and naf_nets_dm.py. Both use the
  row residual times L and bootstrap from V alone. SMQ bounds log diagonals
  and omits batch normalization and weight decay.
- [ICNN](naf-icnn.md), section 6.4 and the Adam branch of the same
  directory's icnn.py. Both include entropy in the current and next Q.
  SMQ uses a simplified convex network, scalar bisection and global
  gradient clipping. The reference clips the TD residual to one before
  differentiation. This can change how rare large rewards influence learning.
- [RBF-DQN](rbfdqn.md), Algorithm 1 and references/RBF-DQN/code/RBFDQN.py.
  Both score all centers with normalized radial weights before taking the
  maximum and average targets after optimization. SMQ smooths distances
  in both paths and keeps raw rewards. The source clips rewards and
  infers timeouts from a step counter in the older Gym API. Explicit
  Gymnasium flags preserve a genuine termination on the last allowed step.

The original ICNN and NAF implementations use temporally correlated noise.
SMQ uses independent Gaussian noise. Q3C uses its reduced Pendulum settings
including gamma 0.98 and noise SD 0.1. The other agents use gamma 0.99
and noise SD 0.2. The Q3C paper does not report MountainCarContinuous.
These runs compare SMQ defaults and cannot isolate architecture effects.

## Independent numerical checks

The hand-computed update cases use one continuing and one terminal sample,
reward 1 and discount 0.5. For Q3C, constant target critics 6 and 4 give
labels [3, 1] and combined loss 5 at zero prediction with separation off.
NAF uses constant V=4 and RBF-DQN uses all center values 4, giving the same
loss. For scalar ICNN, zero online energy and target energy −4 give online
Q(0)=log(2) and next maximum 4+log(2). The expected values are calculated
without calling the policy or target helpers.

## Exploration control

A separate experiment without training used 100 episodes, reseeding both
the environment and NumPy default_rng with the episode index 0–99. At
step zero and every H steps thereafter, draw one uniform float32 action
from [−1, 1] and repeat until the next draw or episode end. With H=1,
0/100 episodes reached the goal. With H=40, 89/100 did. This shows that
temporal persistence can change reward discovery even with the same
marginal action distribution. It does not measure a trained Q3C policy.

## Replay audit at 100,000 steps

The original runs were repeated from d912c13 with seed 0. Replay capacity
exceeded the horizon, so the first 100,000 entries cover every transition.
Training goals count termination flags. Maximum position uses next observations,
including those on the final step. Evaluation uses seeds 100–109.

| Original agent | Training goals | Maximum position | Mean evaluation return |
| --- | ---: | ---: | ---: |
| Q3C | 0 | −0.20333 | −8.089e−6 |
| NAF | 0 | −0.20333 | −5.976e−5 |
| RBF-DQN | 0 | −0.06708 | −0.33149 |
| ICNN | 474 | 0.50853 | 94.95566 |

The goal requires position at least 0.45 and nonnegative velocity.
Three agents never encountered the goal bonus. Their observed rewards
contained only action costs. Zero effort maximizes immediate reward on
that sample. The evidence supports an exploration problem in these runs.
It does not establish that every seed will behave the same way.

To inspect a fresh run, instantiate the chosen agent with
`env="MountainCarContinuous-v0", seed=0` and run the following from a
Python session at the repository root.

```python
from benchmarks.pendulum import evaluate
import numpy as np

model.learn(100_000)
buffer = model.replay_buffer
assert buffer.size == 100_000
print(buffer.data.terminated[:buffer.size].sum())
print(buffer.data.next_observations[:buffer.size, 0].max())
scores = evaluate(model, "MountainCarContinuous-v0")
print(np.mean(scores), np.std(scores))
```

## Q3C initialization comparison

Each variant trained for 100,000 steps from seed 0 in each environment.
Only the last row is the current implementation. The middle row was an
exploratory change that randomized every bias using its layer's fan-in.

| Bias initialization | Pendulum mean ± SD | MountainCar mean | Maximum training position | Training goals |
| --- | ---: | ---: | ---: | ---: |
| All zero | −173.2 ± 68.2 | −8.089e−6 | −0.20333 | 0 |
| All randomized | −997.97 ± 691.64 | −7.962e−7 | −0.01062 | 0 |
| Generator output randomized | −214.14 ± 82.22 | −1.026e−5 | −0.20333 | 0 |

The output-only change addresses the zero-input degeneracy with fewer
changes to the model. Pendulum still lost about 41 return points on this
seed compared with the original. No variant solved MountainCar in this
comparison. Treat the initialization fix as a symmetry correction with
a measured tradeoff, without inferring a general performance improvement.
