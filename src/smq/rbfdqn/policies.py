from dataclasses import dataclass
from functools import partial
from math import isfinite
from typing import Any

import jax
import jax.numpy as j
from jax import Array, random

from ..algorithms.policies import BasePolicy
from ..algorithms.q_learning import State, Training, initial_state, weight


@dataclass(frozen=True)
class Config(Training):
    num_centroids: int = 10
    beta: float = 5.0

    def __post_init__(self):
        super().__post_init__()
        if self.num_centroids < 1 or not isfinite(self.beta) or self.beta <= 0:
            raise ValueError("num_centroids and beta must be positive and finite")


def initialize(c: Config, obs: int, act: int, seed: int) -> State:
    def network(key, out):
        sizes = (obs, *c.hidden_sizes, out)
        return tuple(
            (
                weight(k, m, n),
                random.uniform(random.fold_in(k, 1), (n,), minval=-1.0, maxval=1.0)
                / j.sqrt(m),
            )
            for k, m, n in zip(random.split(key, len(sizes) - 1), sizes, sizes[1:])
        )

    v, a = random.split(random.PRNGKey(seed))
    return initial_state(
        c, (network(v, c.num_centroids), network(a, c.num_centroids * act))
    )


def _heads(p, x):
    def mlp(layers):
        h = x
        for w, b in layers[:-1]:
            h = jax.nn.relu(h @ w + b)
        w, b = layers[-1]
        return h @ w + b

    values = mlp(p[0])
    centers = j.tanh(mlp(p[1])).reshape(*values.shape, -1)
    return values, centers


def _interpolate(beta, values, centers, actions):
    delta = actions[:, :, None, :] - centers[:, None, :, :]
    # Smooth the norm at coincident actions to keep gradients finite.
    distance = j.sqrt(j.sum(delta**2, axis=-1) + 1e-7)
    weights = jax.nn.softmax(-beta * distance, axis=-1)
    return j.einsum("bij,bj->bi", weights, values)


def q_value(c: Config, p: Any, x: Array, u: Array) -> Array:
    return _interpolate(c.beta, *_heads(p, x), u[:, None, :])[:, 0]


def _candidates(c, p, x):
    values, centers = _heads(p, x)
    # Neighboring centers influence each candidate's score.
    return centers, _interpolate(c.beta, values, centers, centers)


def maximum(c: Config, p: Any, x: Array) -> Array:
    return _candidates(c, p, x)[1].max(axis=1)


@partial(jax.jit, static_argnums=0)
def action(c: Config, p: Any, x: Array) -> Array:
    centers, scores = _candidates(c, p, x)
    return centers[j.arange(x.shape[0]), scores.argmax(axis=1)]


class MlpPolicy(BasePolicy[Config]):
    def initialize(self, obs_dim: int, action_dim: int, seed: int) -> State:
        return initialize(self.config, obs_dim, action_dim, seed)

    def predict(self, params: Any, observations: Array) -> Array:
        return action(self.config, params, observations)
