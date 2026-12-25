"""Compare exploration in Q3C on MountainCarContinuous-v0."""

import gymnasium as gym
import numpy as np

from smq import Q3C

ENV = "MountainCarContinuous-v0"


class PersistentQ3C(Q3C):
    """Hold a Gaussian perturbation for 40 steps within each episode."""

    age = 0

    def _action(self, x, deterministic):
        action = super()._action(x, True)
        if deterministic:
            return action
        if self.age % 40 == 0:
            self.noise = self.rng.normal(0, self.config.exploration_noise, action.shape)
        self.age += 1
        return np.clip(action + self.noise, -1, 1)

    def _collect_step(self, x):
        transition = super()._collect_step(x)
        if transition[2]:
            self.age = 0
        return transition


def run(agent: type[Q3C], sigma: float) -> None:
    model = agent(env=ENV, seed=0, exploration_noise=sigma)
    model.learn(100_000)
    replay = model.replay_buffer
    assert replay is not None and replay.size == 100_000
    goals = np.flatnonzero(replay.data.terminated[: replay.size]) + 1
    position = replay.data.next_observations[: replay.size, 0].max()
    model.save(f"runs/q3c-exploration/{agent.__name__}-{sigma}.smq")
    model.env.close()
    env = gym.make(ENV)
    scores = []
    successes = 0
    for seed in range(100, 110):
        x, _ = env.reset(seed=seed)
        score = 0.0
        while True:
            x, reward, term, trunc, _ = env.step(model.predict(x)[0])
            score += float(reward)
            if term or trunc:
                scores.append(score)
                successes += int(term)
                break
    env.close()
    print(
        agent.__name__,
        sigma,
        goals[:1],
        len(goals),
        position,
        successes,
        np.mean(scores),
        np.std(scores),
        flush=True,
    )


if __name__ == "__main__":
    for scale in (1.0, 0.5, 0.3, 0.2, 0.1):
        run(Q3C, scale)
    run(PersistentQ3C, 0.5)
