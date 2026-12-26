import math
from dataclasses import dataclass
from functools import partial
from typing import Any, Literal

import jax
import jax.numpy as j
from jax import Array, random

from ..algorithms.policies import BasePolicy
from ..algorithms.q_learning import State, Training, initial_state, weight


@dataclass(frozen=True)
class Config(Training):
    variant: Literal["naf", "bnaf", "rb-bnaf", "gb-bnaf"] = "naf"
    dt: float = 0.05
    r: float = 0.08
    g: tuple[tuple[float, ...], ...] = ((0.0,), (0.0,), (6.0,))

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.variant not in ("naf", "bnaf", "rb-bnaf", "gb-bnaf"):
            raise ValueError("Unknown NAF variant")
        if not all(math.isfinite(a) and a > 0 for a in (self.dt, self.r)):
            raise ValueError("dt and r must be finite and positive")
        # JSON checkpoints store nested tuples as lists.
        matrix = tuple(tuple(map(float, row)) for row in self.g)
        if not all(math.isfinite(a) for row in matrix for a in row):
            raise ValueError("g must be finite")
        object.__setattr__(self, "g", matrix)


def initialize(c: Config, obs: int, act: int, seed: int) -> State:
    outputs = (1, act, act**2)
    if c.variant == "bnaf":
        outputs = (1, act, act)
    elif c.variant == "rb-bnaf":
        outputs = (1, act)
    elif c.variant == "gb-bnaf":
        if len(c.g) != obs or any(len(row) != act for row in c.g):
            raise ValueError("g must have shape (obs_dim, action_dim)")
        outputs = (1,)

    def network(key, out):
        sizes = (obs, *c.hidden_sizes, out)
        return tuple(
            (weight(k, m, n), j.zeros(n))
            if c.variant == "naf"
            else (random.normal(k, (m, n)) * j.sqrt(2.0 / (m + n)), j.full(n, 0.01))
            for k, m, n in zip(random.split(key, len(sizes) - 1), sizes, sizes[1:])
        )

    return initial_state(
        c,
        tuple(
            network(k, n)
            for k, n in zip(random.split(random.PRNGKey(seed), len(outputs)), outputs)
        ),
    )


def _mlp(layers, x):
    for w, b in layers[:-1]:
        x = jax.nn.relu(x @ w + b)
    w, b = layers[-1]
    return x @ w + b


def _gradient_control(c: Config, layers: Any, x: Array) -> tuple[Array, Array]:
    def values(z):
        v = _mlp(layers, z)[:, 0]
        return v.sum(), v

    # Independent rows make the gradient of the sum a batch of gradients.
    (_, v), dv = jax.value_and_grad(values, has_aux=True)(x)
    # Freeze the derived control during TD regression, matching detached dv.
    return v, jax.lax.stop_gradient((dv @ j.asarray(c.g)) / (2 * c.r))


def _vertex(c: Config, layers: Any, x: Array) -> Array:
    raw = _mlp(layers, x)
    return j.tanh(raw) if c.variant == "naf" else raw


@partial(jax.jit, static_argnums=0)
def _greedy(c: Config, layers: Any, x: Array) -> Array:
    if c.variant == "gb-bnaf":
        return _gradient_control(c, layers, x)[1].clip(-1, 1)
    return _vertex(c, layers, x).clip(-1, 1)


def action(c: Config, p: Any, x: Array) -> Array:
    return _greedy(c, p[0] if c.variant == "gb-bnaf" else p[1], x)


def maximum(c: Config, p: Any, x: Array) -> Array:
    return _mlp(p[0], x)[:, 0]


def q_value(p: Any, x: Array, u: Array, c: Config = Config()) -> Array:
    if c.variant == "gb-bnaf":
        v, vertex = _gradient_control(c, p[0], x)
    else:
        v, vertex = maximum(c, p, x), _vertex(c, p[1], x)
    if c.variant != "naf":
        # A diagonal metric makes box projection exact even for coupled inputs.
        precision = (
            0.5 * j.exp(2 * _mlp(p[2], x).clip(-5, 3))
            if c.variant == "bnaf"
            else c.dt * c.r
        )
        mu = vertex.clip(-1, 1)
        # Factor the difference of squares to avoid cancellation far outside the box.
        return v - j.sum(precision * (u - mu) * ((u - vertex) + (mu - vertex)), axis=1)

    m = u.shape[-1]
    raw = _mlp(p[2], x).reshape(-1, m, m)
    diag = j.diagonal(raw, axis1=1, axis2=2)
    lower = j.tril(raw, -1) + j.eye(m) * j.exp(diag.clip(-5, 3))[:, None, :]
    # Row-vector multiplication avoids materializing the precision matrix.
    delta = j.einsum("bi,bij->bj", u - vertex, lower)
    return v - 0.5 * j.sum(delta**2, axis=1)


class MlpPolicy(BasePolicy[Config]):
    def initialize(self, obs_dim: int, action_dim: int, seed: int) -> State:
        return initialize(self.config, obs_dim, action_dim, seed)

    def predict(self, params: Any, observations: Array) -> Array:
        return action(self.config, params, observations)
