import numpy as np
import pytest

from smq.algorithms.buffers import ReplayBuffer


def test_ring_sampling():
    buffer = ReplayBuffer(3, 2, 1)
    rng = np.random.default_rng(42)
    with pytest.raises(ValueError):
        buffer.sample(rng, 1)
    for i in range(5):
        x = np.full(2, i)
        buffer.add(x, np.array([i / 5]), float(i), x + 1, i == 4)
    assert buffer.size == 3 and buffer.pos == 2
    np.testing.assert_array_equal(buffer.data.rewards, [3, 4, 2])
    sample = buffer.sample(rng, 8, 2)
    assert sample.observations.shape == (2, 8, 2)
    np.testing.assert_array_equal(sample.observations[..., 0], sample.rewards)
    np.testing.assert_array_equal(sample.next_observations, sample.observations + 1)
    np.testing.assert_array_equal(sample.terminated, sample.rewards == 4)
    np.testing.assert_allclose(sample.actions[..., 0], sample.rewards / 5)
