from typing import NamedTuple

import numpy as np


class ReplayBufferSamples(NamedTuple):
    observations: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    next_observations: np.ndarray
    terminated: np.ndarray


class ReplayBuffer:
    """Circular storage of normalized transitions sampled with replacement."""

    def __init__(self, capacity: int, obs_dim: int, action_dim: int) -> None:
        if min(capacity, obs_dim, action_dim) < 1:
            raise ValueError("Replay dimensions must be positive")
        self.capacity = capacity
        self.pos = 0
        self.size = 0
        self.data = ReplayBufferSamples(
            *(
                np.empty((capacity, *shape), np.float32)
                for shape in [(obs_dim,), (action_dim,), (), (obs_dim,), ()]
            )
        )

    def add(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_obs: np.ndarray,
        terminated: bool,
    ) -> None:
        for field, item in zip(
            self.data, (obs, action, reward, next_obs, terminated), strict=True
        ):
            field[self.pos] = item
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.capacity, self.size + 1)

    def sample(
        self, rng: np.random.Generator, batch_size: int, gradient_steps: int = 1
    ) -> ReplayBufferSamples:
        if not self.size:
            raise ValueError("Cannot sample empty replay")
        indices = rng.integers(self.size, size=(gradient_steps, batch_size))
        return ReplayBufferSamples(*(field[indices] for field in self.data))
