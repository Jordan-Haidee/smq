import gymnasium as gym
import jax
import jax.numpy as j
import numpy as np
import pytest
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from smq import ICNN, NAF, Q3C
from smq.common.checkpoint import read_checkpoint, restore_state
from smq.q3c.policies import greedy, interpolate
from smq.q3c.q3c import bellman, repulsion


def test_greedy_and_filter():
    a = j.array([[[-1.0], [0.0], [1.0]], [[1.0], [-1.0], [0.0]]])
    q = j.array([[1.0, 5.0, 2.0], [4.0, 2.0, 1.0]])
    u = greedy(a, q)
    np.testing.assert_array_equal(u, [[0.0], [1.0]])
    np.testing.assert_allclose(interpolate(a, q, u, 0.1, 1), [5, 4])
    # Equal distances and zero smoothing give the mean of the two nearest values.
    np.testing.assert_allclose(
        interpolate(a, q, j.full((2, 1), 0.5), 0.0, 2), [3.5, 2.5]
    )
    np.testing.assert_allclose(interpolate(a, q, u, 0.1, 3), [5, 4], atol=2e-5)


def test_coincident_gradients():
    a = j.zeros((2, 3, 2))
    q = j.ones((2, 3))

    def loss(a, q):
        return repulsion(a) + interpolate(a, q, a[:, 0], 0.1, 3).mean()

    for grad in jax.grad(loss, (0, 1))(a, q):
        assert j.isfinite(grad).all()


class OneStep(gym.Env):
    observation_space = gym.spaces.Box(-3.0, 3.0, (2,))
    action_space = gym.spaces.Box(
        np.array([-3.0, 1.0], np.float32), np.array([1.0, 5.0], np.float32)
    )

    def __init__(self, terminal):
        self.terminal = terminal
        self.resets = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.resets += 1
        return np.zeros(2, np.float32), {}

    def step(self, action):
        assert self.action_space.contains(action)
        return np.ones(2, np.float32), 1.0, self.terminal, not self.terminal, {}


@pytest.mark.parametrize("terminal", [True, False])
@pytest.mark.parametrize("algorithm", [Q3C, NAF, ICNN])
def test_episode_flags(terminal, algorithm):
    env = OneStep(terminal)
    model = algorithm(env=env, seed=2, buffer_size=4)
    model.learn(3)
    assert env.resets == 4
    assert model.replay_buffer is not None
    _, _, r, y, end = model.replay_buffer.data
    np.testing.assert_array_equal(y[:3], 1.0)
    np.testing.assert_allclose(
        bellman(j.array(r[:3]), j.array(end[:3]), j.array(y[:3, 0]), 0.5),
        1.0 if terminal else 1.5,
    )
    for action in model.predict(y[:3], deterministic=False)[0]:
        assert env.action_space.contains(action)


def test_train_log_checkpoint(tmp_path):
    model = Q3C(
        "MlpPolicy",
        gym.make("Pendulum-v1", max_episode_steps=3),
        seed=7,
        hidden_sizes=(16,),
        learning_starts=2,
        buffer_size=8,
        batch_size=4,
        gradient_steps=2,
        k=2,
        tensorboard_log=tmp_path,
    )
    initial = model.state
    assert model.learn(9) is model
    assert int(model.state.count) == 14
    for old, new in zip(
        (initial.params, initial.target), (model.state.params, model.state.target)
    ):
        assert any(
            not np.array_equal(x, y)
            for x, y in zip(jax.tree.leaves(old), jax.tree.leaves(new))
        )
    assert all(np.isfinite(x).all() for x in jax.tree.leaves(model.state))
    events = EventAccumulator(str(tmp_path / "Q3C"))
    events.Reload()
    assert len(events.Scalars("rollout/ep_rew")) == 3
    assert np.isfinite(events.Scalars("train/loss")[0].value)
    path = tmp_path / "模型.smq"
    model.save(path)
    copy = Q3C.load(path)
    for x, y in zip(
        jax.tree.leaves(model.state), jax.tree.leaves(copy.state), strict=True
    ):
        np.testing.assert_array_equal(x, y)
    obs = np.ones((4, 3), np.float32)
    for deterministic in [True, False]:
        np.testing.assert_array_equal(
            model.predict(obs, deterministic)[0], copy.predict(obs, deterministic)[0]
        )
    copy.learn(1)
    assert copy.num_timesteps == 10 and int(copy.state.count) == 16
    with pytest.raises(ValueError):
        Q3C.load(path, OneStep(True))
    with pytest.raises(ValueError):
        read_checkpoint(path, "NAF")
    with pytest.raises(ValueError):
        restore_state(model.state, [np.zeros(1)])
    model.env.close()
    copy.env.close()


def test_invalid_space():
    with pytest.raises(ValueError):
        Q3C(env="CartPole-v1")


def test_q3c_twin_backup():
    from dataclasses import replace

    from smq.algorithms.buffers import ReplayBufferSamples

    model = Q3C(hidden_sizes=(4,), gamma=0.5, separation_loss_coefficient=0.0)
    zeros = jax.tree.map(j.zeros_like, model.state.params)
    generator, scorer = zeros
    # Constant targets give min(6, 4) regardless of the noisy selected action.
    scorer = (*scorer[:-1], (scorer[-1][0], j.array([[6.0], [4.0]])))
    model.state = replace(model.state, params=zeros, target=(generator, scorer))
    model.num_timesteps = 1
    x = np.zeros((1, 2, 3), np.float32)
    batch = ReplayBufferSamples(
        x, x[..., :1], np.ones((1, 2), np.float32), x, np.array([[0, 1]], np.float32)
    )
    # Two half-MSEs at Q=0, with labels 1 + 0.5 * 4 and 1.
    np.testing.assert_allclose(model.train(batch, 10)["loss"], 5.0, rtol=1e-6)
    model.env.close()
