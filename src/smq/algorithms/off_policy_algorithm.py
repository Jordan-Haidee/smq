from abc import abstractmethod
from pathlib import Path
from typing import Self

import jax
import numpy as np

from ..common.logger import log_scalar
from .base_class import BaseAlgorithm
from .buffers import ReplayBuffer, ReplayBufferSamples


class OffPolicyAlgorithm(BaseAlgorithm):
    replay_buffer: ReplayBuffer | None = None

    @abstractmethod
    def train(
        self, batches: ReplayBufferSamples, horizon: int
    ) -> dict[str, jax.Array | float]:
        """Apply the sampled gradient steps and return device-side metrics."""

    def _collect_step(self, x: np.ndarray) -> tuple[np.ndarray, float, bool]:
        assert self.replay_buffer is not None
        if self.num_timesteps < self.config.learning_starts:
            u = self.rng.uniform(-1, 1, self.m)
        else:
            u = self._action(np.asarray(x, np.float32)[None], False)[0]
        # Some environments update the observation array in place during step.
        obs = np.array(x, copy=True)
        y, r, term, trunc, _ = self.env.step(self._scale(u))
        # Keep the final observation and bootstrap through time limits.
        self.replay_buffer.add(obs, u, float(r), y, term)
        return y, float(r), term or trunc

    def learn(
        self,
        total_timesteps: int,
        *,
        log_interval: int = 100,
        tb_log_name: str | None = None,
    ) -> Self:
        if total_timesteps < 1 or log_interval < 1:
            raise ValueError("Expected positive steps and log interval")
        c = self.config
        if self.replay_buffer is None:
            self.replay_buffer = ReplayBuffer(c.buffer_size, self.d, self.m)
        horizon = self.num_timesteps + total_timesteps
        x, _ = self.env.reset(seed=self.seed + self.num_timesteps)
        score = 0.0
        writer = None
        if self.tensorboard_log is not None:
            from tensorboard.summary.writer.event_file_writer import EventFileWriter

            writer = EventFileWriter(
                str(Path(self.tensorboard_log) / (tb_log_name or type(self).__name__))
            )
        try:
            while self.num_timesteps < horizon:
                x, r, done = self._collect_step(x)
                self.num_timesteps += 1
                t = self.num_timesteps
                score += float(r)
                if done:
                    if writer:
                        log_scalar(writer, t, "rollout/ep_rew", score)
                    x, _ = self.env.reset()
                    score = 0.0
                if t > c.learning_starts:
                    batches = self.replay_buffer.sample(
                        self.rng, c.batch_size, c.gradient_steps
                    )
                    metrics = self.train(batches, horizon)
                    if writer and (t % log_interval == 0 or t == horizon):
                        for name, value in metrics.items():
                            log_scalar(writer, t, f"train/{name}", value)
            jax.block_until_ready(self.state)
        finally:
            if writer:
                writer.close()
        return self
