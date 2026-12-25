from dataclasses import dataclass
from functools import partial
from typing import Any, NamedTuple

import jax
import jax.numpy as j
from jax import Array, lax, random, tree


@dataclass(frozen=True)
class Training:
    hidden_sizes: tuple[int, ...] = (64, 64)
    learning_rate: float = 0.001
    gamma: float = 0.99
    tau: float = 0.005
    batch_size: int = 64
    buffer_size: int = 200000
    learning_starts: int = 1000
    gradient_steps: int = 1
    exploration_noise: float = 0.2
    max_grad_norm: float = 10.0

    def __post_init__(self):
        if (
            not self.hidden_sizes
            or min(
                *self.hidden_sizes,
                self.batch_size,
                self.buffer_size,
                self.gradient_steps,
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
            and self.exploration_noise >= 0
        ):
            raise ValueError("Invalid coefficients")


class State(NamedTuple):
    params: Any
    target: Any
    first: Any
    second: Any
    count: Array


def initial_state(p: Any) -> State:
    zero = tree.map(j.zeros_like, p)
    return State(p, p, zero, zero, j.array(0, j.int32))


def weight(key: Array, m: int, n: int) -> Array:
    return random.uniform(key, (m, n), minval=-1.0, maxval=1.0) / j.sqrt(m)


def make_update(q_value, maximum, project=lambda p: p):
    @partial(jax.jit, static_argnums=0)
    def update(c: Training, state: State, batches: tuple) -> tuple[State, Array]:
        def body(s, batch):
            x, u, r, y, terminal = batch
            # Freeze the greedy target throughout this semi-gradient step.
            label = lax.stop_gradient(
                j.where(terminal.astype(bool), r, r + c.gamma * maximum(c, s.target, y))
            )

            def loss(p):
                return j.mean((q_value(p, x, u) - label) ** 2)

            value, g = jax.value_and_grad(loss)(s.params)
            norm = j.sqrt(sum(j.sum(v * v) for v in tree.leaves(g)))
            scale = j.minimum(1.0, c.max_grad_norm / (norm + 1e-6))
            g = tree.map(lambda v: v * scale, g)
            t = s.count + 1
            m = tree.map(lambda m, g: 0.9 * m + 0.1 * g, s.first, g)
            v = tree.map(lambda v, g: 0.999 * v + 0.001 * g * g, s.second, g)
            p = tree.map(
                lambda p, m, v: (
                    p
                    - c.learning_rate
                    * (m / (1 - 0.9**t))
                    / (j.sqrt(v / (1 - 0.999**t)) + 1e-8)
                ),
                s.params,
                m,
                v,
            )

            # Project before averaging to preserve convexity in both networks.
            p = project(p)
            target = tree.map(lambda old, new: old + c.tau * (new - old), s.target, p)
            return State(p, target, m, v, t), value

        result, losses = lax.scan(body, state, batches)
        return result, losses.mean()

    return update
