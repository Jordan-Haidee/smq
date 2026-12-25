from argparse import ArgumentParser
from time import perf_counter

import gymnasium as gym
import numpy as np

from smq import ICNN, NAF, Q3C, RBFDQN


def evaluate(
    model: Q3C | NAF | ICNN | RBFDQN, env_id: str = "Pendulum-v1"
) -> list[float]:
    env = gym.make(env_id)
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
    parser = ArgumentParser()
    algorithms = {a.__name__: a for a in (NAF, ICNN, Q3C, RBFDQN)}
    parser.add_argument("--algo", choices=algorithms, default="Q3C")
    parser.add_argument("--steps", type=int, default=50000)
    parser.add_argument("--env", default="Pendulum-v1")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    model = algorithms[args.algo](env=args.env, seed=args.seed, tensorboard_log="runs")
    steps = args.steps
    print(args, flush=True)
    before = evaluate(model, args.env)
    print("before", np.mean(before), np.std(before), flush=True)
    start = perf_counter()
    model.learn(steps)
    elapsed = perf_counter() - start
    after = evaluate(model, args.env)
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
    filename = (
        "pendulum"
        if (args.algo, args.env, args.seed) == ("Q3C", "Pendulum-v1", 0)
        else f"{args.algo}-{args.seed}"
    )
    model.save(f"runs/{filename}.smq")
    model.env.close()
