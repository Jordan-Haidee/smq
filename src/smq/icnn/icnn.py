from typing import ClassVar

import jax

from ..algorithms.buffers import ReplayBufferSamples
from ..algorithms.off_policy_algorithm import OffPolicyAlgorithm
from ..algorithms.policies import BasePolicy
from ..algorithms.q_learning import make_update
from .policies import Config, MlpPolicy, _project, maximum, q_value

update = make_update(q_value, maximum, _project)


class ICNN(OffPolicyAlgorithm):
    policy_aliases: ClassVar[dict[str, type[BasePolicy]]] = {"MlpPolicy": MlpPolicy}
    config_class = Config

    def train(
        self, batches: ReplayBufferSamples, horizon: int
    ) -> dict[str, jax.Array | float]:
        self.state, loss = update(self.config, self.state, batches)
        return {"loss": loss}
