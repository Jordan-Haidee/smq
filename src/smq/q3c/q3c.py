from functools import partial
from typing import ClassVar

import jax
import jax.numpy as j
from jax import Array, lax, random, tree

from ..algorithms.buffers import ReplayBufferSamples
from ..algorithms.off_policy_algorithm import OffPolicyAlgorithm
from ..algorithms.policies import BasePolicy
from .policies import Config, MlpPolicy, State, greedy, interpolate, points


def repulsion(a: Array) -> Array:
    # Penalize close pairs to keep control points spread across the action space.
    n = a.shape[1]
    d2 = j.square(a[:, :, None] - a[:, None]).sum(-1)
    # Keep the square-root derivative finite even for identical points.
    inv = 1 / (j.sqrt(j.maximum(d2, 1e-18)) + 1e-6)
    return j.where(j.eye(n, dtype=bool), 0.0, inv).sum() / (len(a) * n * (n - 1))


def bellman(r: Array, terminated: Array, next_q: Array, gamma: float) -> Array:
    return j.where(terminated.astype(bool), r, r + gamma * next_q)


@partial(jax.jit, static_argnums=0)
def update(
    c: Config, state: State, batches: tuple, step: int, horizon: int
) -> tuple[State, Array]:
    # Match the reference step hook. Refresh targets before the gradient steps.
    target = lax.cond(
        step % c.target_update_interval == 0,
        lambda: tree.map(lambda t, p: t + c.tau * (p - t), state.target, state.params),
        lambda: state.target,
    )
    smooth = smoothing(c, step, horizon)

    def body(s, batch):
        x, u, r, y, terminal = batch
        key, noise = random.split(s.key)
        a, q = jax.vmap(points, (0, None, None))(target, y, c.num_control_points)
        eps = (random.normal(noise, u.shape) * c.target_policy_noise).clip(
            -c.target_noise_clip, c.target_noise_clip
        )
        # Critic one selects the action. Both targets score the same noisy action
        # so their minimum can limit overestimation.
        action = (greedy(a[0], q[0]) + eps).clip(-1, 1)
        nxt = jax.vmap(lambda ai, qi: interpolate(ai, qi, action, smooth, c.k))(
            a, q
        ).min(0)
        label = bellman(r, terminal, nxt, c.gamma)

        def loss(p):
            ai, qi = points(p, x, c.num_control_points)
            err = interpolate(ai, qi, u, smooth, c.k) - label
            return 0.5 * (
                j.mean(err**2) + c.separation_loss_coefficient * repulsion(ai)
            )

        def gradient(p):
            value, g = jax.value_and_grad(loss)(p)
            norm = j.sqrt(sum(j.sum(v * v) for v in tree.leaves(g)))
            scale = j.minimum(1.0, c.max_grad_norm / (norm + 1e-6))
            return value, tree.map(lambda v: v * scale, g)

        # Clip each critic independently so one large gradient cannot shrink both.
        values, g = jax.vmap(gradient)(s.params)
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
        return State(p, target, m, v, t, key), values.sum()

    result, losses = lax.scan(body, state, batches)
    return result, losses.mean()


def smoothing(c: Config, t: int, horizon: int) -> float:
    return c.smoothing_value * (1 - t / horizon) ** 2


class Q3C(OffPolicyAlgorithm):
    policy_aliases: ClassVar[dict[str, type[BasePolicy]]] = {"MlpPolicy": MlpPolicy}
    config_class = Config

    def train(
        self, batches: ReplayBufferSamples, horizon: int
    ) -> dict[str, jax.Array | float]:
        self.state, loss = update(
            self.config, self.state, batches, self.num_timesteps, horizon
        )
        return {
            "loss": loss,
            "smoothing": smoothing(self.config, self.num_timesteps, horizon),
        }
