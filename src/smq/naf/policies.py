from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as j
from jax import Array, random

from ..algorithms.policies import BasePolicy
from ..algorithms.q_learning import State, Training, initial_state, weight


@dataclass(frozen=True)
class Config(Training):
    pass


def initialize(c: Config, obs: int, act: int, seed: int) -> State:
    def network(key, out):
        sizes = (obs, *c.hidden_sizes, out)
        return tuple(
            (weight(k, m, n), j.zeros(n))
            for k, m, n in zip(random.split(key, len(sizes) - 1), sizes, sizes[1:])
        )

    return initial_state(
        c,
        tuple(
            network(k, n)
            for k, n in zip(random.split(random.PRNGKey(seed), 3), (1, act, act**2))
        ),
    )


def _mlp(layers, x):
    for w, b in layers[:-1]:
        x = jax.nn.relu(x @ w + b)
    w, b = layers[-1]
    return x @ w + b


@jax.jit
def _mean(p, x):
    return j.tanh(_mlp(p, x))


def action(c: Config, p: Any, x: Array) -> Array:
    return _mean(p[1], x)


def maximum(c: Config, p: Any, x: Array) -> Array:
    return _mlp(p[0], x)[:, 0]


def q_value(p: Any, x: Array, u: Array) -> Array:
    m = u.shape[-1]
    raw = _mlp(p[2], x).reshape(-1, m, m)
    diag = j.diagonal(raw, axis1=1, axis2=2)
    lower = j.tril(raw, -1) + j.eye(m) * j.exp(diag.clip(-5, 3))[:, None, :]
    # Row-vector multiplication avoids materializing the precision matrix.
    delta = j.einsum("bi,bij->bj", u - _mean(p[1], x), lower)
    return _mlp(p[0], x)[:, 0] - 0.5 * j.sum(delta**2, axis=1)


class MlpPolicy(BasePolicy[Config]):
    def initialize(self, obs_dim: int, action_dim: int, seed: int) -> State:
        return initialize(self.config, obs_dim, action_dim, seed)

    def predict(self, params: Any, observations: Array) -> Array:
        return action(self.config, params, observations)
