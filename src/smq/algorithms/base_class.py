from abc import ABC, abstractmethod
from dataclasses import asdict
from pathlib import Path
from typing import Any, ClassVar, Self

import gymnasium as gym
import numpy as np

from ..common.checkpoint import read_checkpoint, restore_state, save_checkpoint
from .policies import BasePolicy


class BaseAlgorithm(ABC):
    """Environment validation, inference and checkpoint lifecycle."""

    policy_aliases: ClassVar[dict[str, type[BasePolicy]]]
    config_class: type[Any]

    @abstractmethod
    def learn(
        self,
        total_timesteps: int,
        *,
        log_interval: int = 100,
        tb_log_name: str | None = None,
    ) -> Self: ...

    config: Any
    state: Any
    policy: BasePolicy

    def __init__(
        self,
        policy: str = "MlpPolicy",
        env: str | gym.Env = "Pendulum-v1",
        *,
        seed: int = 0,
        tensorboard_log: str | Path | None = None,
        **kwargs: Any,
    ) -> None:
        if policy not in self.policy_aliases:
            raise ValueError(
                f"Unknown policy {policy!r}. Expected one of {list(self.policy_aliases)}"
            )
        if "hidden_sizes" in kwargs:
            kwargs["hidden_sizes"] = tuple(kwargs["hidden_sizes"])
        self.config = self.config_class(**kwargs)
        self.policy = self.policy_aliases[policy](self.config)
        self.seed = seed
        self.env = gym.make(env) if isinstance(env, str) else env
        obs, act = self.env.observation_space, self.env.action_space
        for space in (obs, act):
            if (
                not isinstance(space, gym.spaces.Box)
                or len(space.shape) != 1
                or not space.shape[0]
                or not np.issubdtype(space.dtype, np.floating)
            ):
                raise ValueError("Expected vector floating-point Box spaces")
        assert isinstance(act, gym.spaces.Box) and isinstance(obs, gym.spaces.Box)
        if not act.is_bounded() or np.any(act.high <= act.low):
            raise ValueError("Require finite nonempty action bounds")
        self.low, self.high = act.low, act.high
        self.d, self.m = obs.shape[0], act.shape[0]
        self.rng = np.random.default_rng(seed)
        self.num_timesteps = 0
        self.tensorboard_log = tensorboard_log
        self.state = self.policy.initialize(self.d, self.m, self.seed)

    def _action(self, x, deterministic):
        u = np.asarray(self.policy.predict(self.state.params, x))
        if not deterministic:
            u = (u + self.rng.normal(0, self.config.exploration_noise, u.shape)).clip(
                -1, 1
            )
        return u

    def _scale(self, u):
        return np.clip(
            self.low + (u + 1) * 0.5 * (self.high - self.low), self.low, self.high
        ).astype(self.low.dtype)

    def predict(
        self, observation: np.ndarray, deterministic: bool = True
    ) -> tuple[np.ndarray, None]:
        x = np.asarray(observation, np.float32)
        if x.ndim not in (1, 2) or x.shape[-1] != self.d:
            raise ValueError("Unexpected observation shape")
        a = self._scale(self._action(x.reshape(-1, self.d), deterministic))
        return (a[0] if x.ndim == 1 else a), None

    def save(self, path: str | Path) -> None:
        meta = {
            "config": asdict(self.config),
            "seed": self.seed,
            "steps": self.num_timesteps,
            "obs_dim": self.d,
            "low": self.low.tolist(),
            "high": self.high.tolist(),
            "rng": self.rng.bit_generator.state,
        }
        save_checkpoint(path, type(self).__name__, meta, self.state)

    @classmethod
    def load(
        cls,
        path: str | Path,
        env: str | gym.Env = "Pendulum-v1",
        *,
        tensorboard_log: str | Path | None = None,
    ) -> Self:
        meta, arrays = read_checkpoint(path, cls.__name__)
        model = cls(
            env=env,
            seed=meta["seed"],
            tensorboard_log=tensorboard_log,
            **meta["config"],
        )
        if (
            model.d != meta["obs_dim"]
            or not np.array_equal(model.low, meta["low"])
            or not np.array_equal(model.high, meta["high"])
        ):
            raise ValueError("Incompatible environment spaces")
        model.state = restore_state(model.state, arrays)
        model.num_timesteps = meta["steps"]
        model.rng.bit_generator.state = meta["rng"]
        return model
