from dataclasses import dataclass
from functools import partial
from typing import Any

import jax
import jax.numpy as j
import optax
from jax import Array, lax, random, tree

from ..algorithms.policies import BasePolicy
from ..algorithms.q_learning import State as QLearningState


@dataclass(frozen=True)
class Config:
    hidden_sizes: tuple[int, ...] = (64, 64)
    num_control_points: int = 3
    k: int = 3
    learning_rate: float = 0.001
    gamma: float = 0.98
    tau: float = 0.005
    target_update_interval: int = 4
    batch_size: int = 64
    buffer_size: int = 200000
    learning_starts: int = 1000
    gradient_steps: int = 1
    exploration_noise: float = 0.1
    target_policy_noise: float = 0.2
    target_noise_clip: float = 0.5
    smoothing_value: float = 0.1
    separation_loss_coefficient: float = 0.01
    max_grad_norm: float = 10.0

    def __post_init__(self):
        if not 1 <= self.k <= self.num_control_points or self.num_control_points < 2:
            raise ValueError("Require N >= 2 and 1 <= k <= N")
        if (
            min(
                self.batch_size,
                self.buffer_size,
                self.gradient_steps,
                self.target_update_interval,
                *self.hidden_sizes,
            )
            < 1
            or self.learning_starts < 0
        ):
            raise ValueError("Invalid training sizes")
        if not (
            0 <= self.gamma <= 1
            and 0 <= self.tau <= 1
            and self.learning_rate > 0
            and self.max_grad_norm > 0
            and min(
                self.exploration_noise,
                self.target_policy_noise,
                self.target_noise_clip,
                self.smoothing_value,
                self.separation_loss_coefficient,
            )
            >= 0
        ):
            raise ValueError("Invalid training coefficients")


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class State(QLearningState):
    key: Array


def initialize(c: Config, obs: int, act: int, seed: int) -> State:
    def mlp(key, sizes, *, generator=False):
        return tuple(
            # Independent biases break control-point symmetry at zero observations.
            (
                random.uniform(r, (m, n), minval=-1.0, maxval=1.0) / j.sqrt(m),
                random.uniform(random.fold_in(r, 1), (n,), minval=-1.0, maxval=1.0)
                / j.sqrt(m)
                if generator and i == len(sizes) - 2
                else j.zeros(n),
            )
            for i, (r, m, n) in enumerate(
                zip(random.split(key, len(sizes) - 1), sizes, sizes[1:])
            )
        )

    def critic(key):
        g, h = random.split(key)
        return mlp(
            g, (obs, *c.hidden_sizes, c.num_control_points * act), generator=True
        ), mlp(h, (obs + act, *c.hidden_sizes, 1))

    key, init = random.split(random.PRNGKey(seed))
    p = jax.vmap(critic)(random.split(init, 2))
    return State(p, p, optax.adam(c.learning_rate).init(p), key)


def _mlp(layers, x):
    for w, b in layers[:-1]:
        x = jax.nn.relu(x @ w + b)
    w, b = layers[-1]
    return x @ w + b


def points(params: Any, x: Array, n: int) -> tuple[Array, Array]:
    # A shared scorer conditions each value on its proposed action (Section 4.2).
    g, h = params
    a = j.tanh(_mlp(g, x)).reshape(x.shape[0], n, -1)
    inputs = j.concatenate(
        (j.broadcast_to(x[:, None, :], (*a.shape[:2], x.shape[-1])), a), -1
    )
    return a, _mlp(h, inputs)[..., 0]


def greedy(a: Array, q: Array) -> Array:
    # Eq. (5) reduces continuous action selection to a search over N scores.
    return a[j.arange(len(a)), q.argmax(-1)]


@partial(jax.jit, static_argnums=2)
def policy(params: Any, x: Array, n: int) -> Array:
    return greedy(*points(tree.map(lambda t: t[0], params), x, n))


def interpolate(a: Array, q: Array, u: Array, c: Array | float, k: int) -> Array:
    # Normalize only the gaps in the weights to preserve the reward scale (Eqs. 3–4).
    hi = q.max(-1, keepdims=True)
    gap = (hi - q) / (hi - q.min(-1, keepdims=True) + 1e-6)
    d2 = j.square(a - u[:, None, :]).sum(-1)
    w = 1 / (j.maximum(d2, 1e-6) + 1e-6 + c * gap)
    if k < q.shape[-1]:
        # Rank by relevance, which combines distance and the gap to the best score.
        w, idx = lax.top_k(w, k)
        q = j.take_along_axis(q, idx, -1)
    return (q * w).sum(-1) / w.sum(-1)


def action(c: Config, params: Any, x: Array) -> Array:
    return policy(params, x, c.num_control_points)


class MlpPolicy(BasePolicy[Config]):
    def initialize(self, obs_dim: int, action_dim: int, seed: int) -> State:
        return initialize(self.config, obs_dim, action_dim, seed)

    def predict(self, params: Any, observations: Array) -> Array:
        return action(self.config, params, observations)
