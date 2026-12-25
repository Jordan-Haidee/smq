from functools import lru_cache, partial
from typing import ClassVar

import jax

from ..algorithms.buffers import ReplayBufferSamples
from ..algorithms.off_policy_algorithm import OffPolicyAlgorithm
from ..algorithms.policies import BasePolicy
from ..algorithms.q_learning import make_update
from .policies import Config, MlpPolicy, maximum, q_value


@lru_cache
def _update(config: Config):
    return make_update(partial(q_value, config), maximum)


class RBFDQN(OffPolicyAlgorithm):
    policy_aliases: ClassVar[dict[str, type[BasePolicy]]] = {"MlpPolicy": MlpPolicy}
    config_class = Config

    def train(
        self, batches: ReplayBufferSamples, horizon: int
    ) -> dict[str, jax.Array | float]:
        self.state, loss = _update(self.config)(self.config, self.state, batches)
        return {"loss": loss}
