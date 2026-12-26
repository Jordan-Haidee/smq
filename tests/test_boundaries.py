from dataclasses import replace
from functools import partial

import gymnasium as gym
import jax
import jax.numpy as j
import numpy as np
import pytest

from smq import ICNN, NAF, Q3C, RBFDQN
from smq.q3c.policies import points


class ReusedObservation(gym.Env):
    observation_space = gym.spaces.Box(-4.0, 4.0, (2,))
    action_space = gym.spaces.Box(-1.0, 1.0, (1,))

    def __init__(self):
        self.obs = np.zeros(2, np.float32)
        self.resets = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.resets += 1
        self.obs.fill(0)
        return self.obs, {}

    def step(self, action):
        self.obs += 1
        # Ordinary step, timeout, termination, then both flags together.
        return self.obs, 1.0, self.resets >= 2, self.obs[0] == 2 or self.resets == 3, {}


@pytest.mark.parametrize(
    "algorithm",
    [
        Q3C,
        NAF,
        ICNN,
        RBFDQN,
        partial(NAF, variant="bnaf"),
        partial(NAF, variant="rb-bnaf"),
        partial(NAF, variant="gb-bnaf", g=((0.0,), (1.0,))),
    ],
)
def test_transition_and_backup(algorithm):
    env = ReusedObservation()
    model = algorithm(env=env, buffer_size=4, hidden_sizes=(8,))
    model.learn(4)
    assert env.resets == 4
    assert model.replay_buffer is not None
    data = model.replay_buffer.data
    np.testing.assert_array_equal(data.terminated, [0, 0, 1, 1])
    np.testing.assert_array_equal(data.next_observations[:, 0], [1, 2, 1, 1])
    np.testing.assert_array_equal(data.observations[:, 0], [0, 1, 0, 0])

    # Test the actual compiled update. A terminal target must ignore changes
    # to the target network, while a timeout must retain its contribution.
    initial = model.state

    shifted = replace(
        initial, target=jax.tree.map(lambda x: j.full_like(x, 0.2), initial.target)
    )

    def loss(state, index):
        model.state = state
        batch = type(data)(*(x[None, index : index + 1] for x in data))
        return float(model.train(batch, 10)["loss"])

    for index in range(4):
        assert (loss(initial, index) == loss(shifted, index)) == (index >= 2)


def test_q3c_zero_state_control_points():
    model = Q3C(seed=0)
    a, _ = jax.vmap(points, (0, None, None))(model.state.params, j.zeros((1, 3)), 3)
    for critic in np.asarray(a):
        assert len(np.unique(critic[0], axis=0)) == 3
    model.env.close()


@pytest.mark.parametrize("algorithm", [NAF, ICNN, RBFDQN])
def test_known_value_backup(algorithm):
    from smq.algorithms.buffers import ReplayBufferSamples

    model = algorithm(hidden_sizes=(4,), gamma=0.5)
    online = jax.tree.map(j.zeros_like, model.state.params)
    if algorithm is ICNN:
        # Zero energy gives Q(0) = log(2). Lower target energy by four.
        target = (*online[:-1], dict(online[-1], bias=j.array([-4.0])))
        baseline = np.log(2)
    else:
        # NAF has V=4. Equal RBF values give 4 for every action.
        layers = online[0]
        w, b = layers[-1]
        target = ((*layers[:-1], (w, j.full_like(b, 4.0))), *online[1:])
        baseline = 0.0
    model.state = replace(model.state, params=online, target=target)
    x = np.zeros((1, 2, 3), np.float32)
    batch = ReplayBufferSamples(
        x, x[..., :1], np.ones((1, 2), np.float32), x, np.array([[0, 1]], np.float32)
    )
    labels = np.array([1 + 0.5 * (4 + baseline), 1])
    expected = np.mean((labels - baseline) ** 2)
    np.testing.assert_allclose(model.train(batch, 10)["loss"], expected, rtol=1e-6)
    model.env.close()
