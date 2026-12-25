from dataclasses import dataclass
from functools import partial
from typing import Any, cast

import jax
import jax.numpy as j
import optax
from jax import Array, lax, random

from ..algorithms.policies import BasePolicy
from ..algorithms.q_learning import State, Training, initial_state, weight


@dataclass(frozen=True)
class Config(Training):
    solver_steps: int = 24

    def __post_init__(self):
        super().__post_init__()
        if self.solver_steps < 1:
            raise ValueError("Expected positive solver_steps")


def initialize(c: Config, obs: int, act: int, seed: int) -> State:
    keys = iter(random.split(random.PRNGKey(seed), 5 * (len(c.hidden_sizes) + 1)))
    layers = []
    d = obs
    prev = 0
    for n in (*c.hidden_sizes, 1):

        def w(i, o):
            return weight(next(keys), i, o)

        layers.append(
            {
                "state": w(d, n),
                "bias": j.zeros(n),
                "gate": w(d, act),
                "action": w(act, n),
                "hidden": w(d, n),
                "positive": j.abs(w(prev, n)) / j.sqrt(prev) if prev else None,
            }
        )
        prev = d = n
    return initial_state(c, tuple(layers))


def _project(p):
    return tuple(
        dict(layer, positive=j.maximum(layer["positive"], 0)) if i else layer
        for i, layer in enumerate(p)
    )


def q_value(p: Any, x: Array, u: Array) -> Array:
    z = None
    for i, layer in enumerate(p):
        # State-dependent affine action paths preserve convexity in u.
        energy = (
            x @ layer["state"]
            + layer["bias"]
            + (u * (1 + x @ layer["gate"])) @ layer["action"]
        )
        if z is not None:
            energy = energy + z @ layer["positive"]
        if i < len(p) - 1:
            z = jax.nn.softplus(energy)
            x = jax.nn.relu(x @ layer["hidden"])
    # Binary entropy keeps gradients finite at the box edges via a small contraction.
    prob = 0.5 + 0.49999 * u
    entropy = -j.sum(prob * j.log(prob) + (1 - prob) * j.log1p(-prob), axis=1)
    return entropy - energy[:, 0]


@partial(jax.jit, static_argnums=0)
def action(c: Config, p: Any, x: Array) -> Array:
    a = j.zeros((x.shape[0], p[0]["action"].shape[0]))
    grad = jax.grad(lambda u: q_value(p, x, u).sum())
    if a.shape[1] == 1:
        # Concavity makes the derivative monotone, including boundary optima.
        def bisect(i, bounds):
            lo, hi = bounds
            mid = (lo + hi) * 0.5
            right = grad(mid) > 0
            return j.where(right, mid, lo), j.where(right, hi, mid)

        lo, hi = lax.fori_loop(0, min(c.solver_steps, 24), bisect, (a - 1, a + 1))
        return (lo + hi) * 0.5

    optimizer = optax.adam(0.1)

    def ascend(_, carry):
        u, opt_state, best, score = carry
        # Minimize negative Q and project each candidate into the action box.
        updates, opt_state = optimizer.update(-grad(u), opt_state, u)
        u = cast(Array, optax.apply_updates(u, updates)).clip(-1, 1)
        value = q_value(p, x, u)
        return (
            u,
            opt_state,
            j.where((value > score)[:, None], u, best),
            j.maximum(score, value),
        )

    return lax.fori_loop(
        0, c.solver_steps, ascend, (a, optimizer.init(a), a, q_value(p, x, a))
    )[2]


def maximum(c: Config, p: Any, x: Array) -> Array:
    return q_value(p, x, action(c, p, x))


class MlpPolicy(BasePolicy[Config]):
    def initialize(self, obs_dim: int, action_dim: int, seed: int) -> State:
        return initialize(self.config, obs_dim, action_dim, seed)

    def predict(self, params: Any, observations: Array) -> Array:
        return action(self.config, params, observations)
