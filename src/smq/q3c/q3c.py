from dataclasses import asdict
from pathlib import Path
from typing import Any, Self

import gymnasium as gym
import jax
import numpy as np

from ..common.checkpoint import read_checkpoint, restore_state, save_checkpoint
from ..common.logger import log_scalar
from .core import Config, initialize, policy, update


class Q3C:
    def __init__(
        self,
        policy: str = "MlpPolicy",
        env: str | gym.Env = "Pendulum-v1",
        *,
        seed: int = 0,
        tensorboard_log: str | Path | None = None,
        **kwargs: Any,
    ) -> None:
        if policy != "MlpPolicy":
            raise ValueError("Only MlpPolicy is supported")
        if "hidden_sizes" in kwargs:
            kwargs["hidden_sizes"] = tuple(kwargs["hidden_sizes"])
        self.config = Config(**kwargs)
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
        self.state = initialize(self.config, self.d, self.m, seed)
        self.rng = np.random.default_rng(seed)
        self.num_timesteps = 0
        self.tensorboard_log = tensorboard_log
        self._buffer = None
        self._size = 0
        self._pos = 0

    def _action(self, x, deterministic):
        u = np.asarray(policy(self.state.params, x, self.config.num_control_points))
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

    def learn(
        self, total_timesteps: int, *, log_interval: int = 100, tb_log_name: str = "Q3C"
    ) -> Self:
        if total_timesteps < 1 or log_interval < 1:
            raise ValueError("Expected positive steps and log interval")
        c = self.config
        if self._buffer is None:
            self._buffer = tuple(
                np.empty((c.buffer_size, *shape), np.float32)
                for shape in [(self.d,), (self.m,), (), (self.d,), ()]
            )
        horizon = self.num_timesteps + total_timesteps
        x, _ = self.env.reset(seed=self.seed + self.num_timesteps)
        score = 0.0
        writer = None
        if self.tensorboard_log is not None:
            from tensorboard.summary.writer.event_file_writer import EventFileWriter

            writer = EventFileWriter(str(Path(self.tensorboard_log) / tb_log_name))
        try:
            while self.num_timesteps < horizon:
                if self.num_timesteps < c.learning_starts:
                    u = self.rng.uniform(-1, 1, self.m)
                else:
                    u = self._action(np.asarray(x, np.float32)[None], False)[0]
                y, r, term, trunc, _ = self.env.step(self._scale(u))
                # Replay uses normalized actions. Only the environment sees physical units.
                # Store the final observation before reset so time limits can bootstrap.
                for buf, item in zip(self._buffer, (x, u, r, y, term)):
                    buf[self._pos] = item
                self._pos = (self._pos + 1) % c.buffer_size
                self._size = min(c.buffer_size, self._size + 1)
                self.num_timesteps += 1
                t = self.num_timesteps
                score += float(r)
                x = y
                if term or trunc:
                    if writer:
                        log_scalar(writer, t, "rollout/ep_rew", score)
                    x, _ = self.env.reset()
                    score = 0.0
                if t > c.learning_starts:
                    idx = self.rng.integers(
                        self._size, size=(c.gradient_steps, c.batch_size)
                    )
                    self.state, loss = update(
                        c, self.state, tuple(b[idx] for b in self._buffer), t, horizon
                    )
                    if writer and (t % log_interval == 0 or t == horizon):
                        log_scalar(writer, t, "train/loss", loss)
                        log_scalar(
                            writer,
                            t,
                            "train/smoothing",
                            c.smoothing_value * (1 - t / horizon) ** 2,
                        )
            jax.block_until_ready(self.state)
        finally:
            if writer:
                writer.close()
        return self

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
        save_checkpoint(path, "Q3C", meta, self.state)

    @classmethod
    def load(
        cls,
        path: str | Path,
        env: str | gym.Env = "Pendulum-v1",
        *,
        tensorboard_log: str | Path | None = None,
    ) -> Self:
        meta, arrays = read_checkpoint(path, "Q3C")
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
