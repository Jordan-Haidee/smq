from dataclasses import dataclass
from functools import partial
from typing import Any, cast

import jax
import jax.numpy as j
import optax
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


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class State:
    params: Any
    target: Any
    opt_state: optax.OptState

    @property
    def count(self) -> Array:
        adam, _ = cast(tuple[optax.ScaleByAdamState, optax.EmptyState], self.opt_state)
        return j.asarray(adam.count)


def initial_state(c: Training, p: Any) -> State:
    return State(p, p, optax.adam(c.learning_rate).init(p))


def weight(key: Array, m: int, n: int) -> Array:
    return random.uniform(key, (m, n), minval=-1.0, maxval=1.0) / j.sqrt(m)


def make_update(q_value, maximum, project=lambda p: p):
    @partial(jax.jit, static_argnums=0)
    def update(c: Training, state: State, batches: tuple) -> tuple[State, Array]:
        optimizer = optax.adam(c.learning_rate)
        clip = optax.clip_by_global_norm(c.max_grad_norm)

        def body(s, batch):
            x, u, r, y, terminal = batch
            # Freeze the greedy target throughout this semi-gradient step.
            label = lax.stop_gradient(
                j.where(terminal.astype(bool), r, r + c.gamma * maximum(c, s.target, y))
            )

            def loss(p):
                return j.mean((q_value(p, x, u) - label) ** 2)

            value, g = jax.value_and_grad(loss)(s.params)
            g, _ = clip.update(g, clip.init(s.params))
            updates, opt_state = optimizer.update(g, s.opt_state, s.params)
            p = optax.apply_updates(s.params, updates)

            # Project before averaging to preserve convexity in both networks.
            p = project(p)
            target = tree.map(lambda old, new: old + c.tau * (new - old), s.target, p)
            return State(p, target, opt_state), value

        result, losses = lax.scan(body, state, batches)
        return result, losses.mean()

    return update
