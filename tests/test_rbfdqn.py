import gymnasium as gym
import jax
import jax.numpy as j
import numpy as np
import pytest

from smq import RBFDQN
from smq.rbfdqn import policies as core
from smq.rbfdqn.rbfdqn import _update


def test_centroid_search():
    c = core.Config(num_centroids=3, beta=2)
    centers = np.array([[-0.9, 0], [-0.8, 0], [0.8, 0.5]])
    values = np.array([3.0, -5.0, 2.0])
    p = (
        ((j.zeros((1, 3)), j.asarray(values)),),
        ((j.zeros((1, 6)), j.asarray(np.arctanh(centers).flatten())),),
    )
    x = j.ones((2, 1))
    weights = np.exp(-2 * np.sqrt(((centers[:, None] - centers) ** 2).sum(-1) + 1e-7))
    scores = weights @ values / weights.sum(1)
    assert scores.argmax() == 2
    u = core.action(c, p, x)
    np.testing.assert_allclose(u, np.tile(centers[2], (2, 1)), atol=1e-6)
    np.testing.assert_allclose(core.maximum(c, p, x), scores.max(), atol=1e-6)
    np.testing.assert_allclose(core.q_value(c, p, x, u), scores.max(), atol=1e-6)
    grads = jax.grad(lambda params: core.q_value(c, params, x, u).sum())(p)
    assert all(np.isfinite(g).all() for g in jax.tree.leaves(grads))


@pytest.mark.parametrize("terminal", [True, False])
def test_episode_backup(terminal):
    class OneStep(gym.Wrapper):
        def step(self, action):
            assert self.action_space.contains(action)
            return np.ones(3, np.float32), 1.0, terminal, not terminal, {}

    model = RBFDQN(
        env=OneStep(gym.make("Pendulum-v1")),
        seed=3,
        buffer_size=2,
        hidden_sizes=(8,),
        gamma=0.5,
    )
    model.learn(2)
    assert model.replay_buffer is not None
    batch = model.replay_buffer.data
    np.testing.assert_array_equal(batch.terminated, terminal)
    np.testing.assert_array_equal(batch.next_observations, 1)
    c, s = model.config, model.state
    new, loss = _update(c)(c, s, tuple(a[None] for a in batch))
    target = (
        1
        if terminal
        else 1 + 0.5 * core.maximum(c, s.target, j.asarray(batch.next_observations))
    )
    q = core.q_value(
        c, s.params, j.asarray(batch.observations), j.asarray(batch.actions)
    )
    np.testing.assert_allclose(loss, j.mean((q - target) ** 2), atol=1e-6)
    for online, old, updated in zip(
        *map(jax.tree.leaves, (new.params, s.target, new.target))
    ):
        np.testing.assert_allclose(updated, old + c.tau * (online - old), atol=1e-6)
    model.env.close()
