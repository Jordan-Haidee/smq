from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from jax import Array


@dataclass(frozen=True)
class BasePolicy[C](ABC):
    """A stateless policy. Parameters are supplied by the algorithm."""

    config: C

    @abstractmethod
    def initialize(self, obs_dim: int, action_dim: int, seed: int) -> Any: ...

    @abstractmethod
    def predict(self, params: Any, observations: Array) -> Array:
        """Return a batch of normalized actions."""
