from dataclasses import dataclass
from functools import partial
from typing import Any, NamedTuple

import jax
import jax.numpy as j
from jax import Array, lax, random, tree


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


class State(NamedTuple):
    params: Any
    target: Any
    first: Any
    second: Any
    count: Array
    key: Array


def initialize(c: Config, obs: int, act: int, seed: int) -> State:
    def mlp(key, sizes):
        return tuple(
            (random.uniform(r, (m, n), minval=-1.0, maxval=1.0) / j.sqrt(m), j.zeros(n))
            for r, m, n in zip(random.split(key, len(sizes) - 1), sizes, sizes[1:])
        )

    def critic(key):
        g, h = random.split(key)
        return mlp(g, (obs, *c.hidden_sizes, c.num_control_points * act)), mlp(
            h, (obs + act, *c.hidden_sizes, 1)
        )

    key, init = random.split(random.PRNGKey(seed))
    p = jax.vmap(critic)(random.split(init, 2))
    z = tree.map(j.zeros_like, p)
    return State(p, p, z, z, j.array(0, j.int32), key)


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
    smooth = c.smoothing_value * (1 - step / horizon) ** 2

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
