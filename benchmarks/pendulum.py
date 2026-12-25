from time import perf_counter

import gymnasium as gym
import numpy as np

from smq import Q3C


def evaluate(model: Q3C) -> list[float]:
    env = gym.make("Pendulum-v1")
    scores = []
    for seed in range(100, 110):
        x, _ = env.reset(seed=seed)
        score = 0.0
        while True:
            x, r, term, trunc, _ = env.step(model.predict(x)[0])
            score += float(r)
            if term or trunc:
                break
        scores.append(score)
    env.close()
    return scores


if __name__ == "__main__":
    model = Q3C(tensorboard_log="runs")
    steps = 50000
    before = evaluate(model)
    print("before", np.mean(before), np.std(before), flush=True)
    start = perf_counter()
    model.learn(steps)
    elapsed = perf_counter() - start
    after = evaluate(model)
    print(
        "after",
        np.mean(after),
        np.std(after),
        "seconds",
        elapsed,
        "steps/s",
        steps / elapsed,
        flush=True,
    )
    model.save("runs/pendulum.smq")
    model.env.close()
