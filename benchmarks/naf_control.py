"""Benchmark all NAF critics on the two SMQ continuous control tasks."""

import json
from argparse import ArgumentParser
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from typing import Any

import gymnasium as gym
import jax
import numpy as np

from smq import NAF


def evaluate(model: NAF, env_id: str) -> list[dict]:
    episodes = []
    with gym.make(env_id) as env:
        for seed in range(100, 110):
            obs, _ = env.reset(seed=seed)
            score = 0.0
            length = 0
            while True:
                obs, reward, terminated, truncated, _ = env.step(model.predict(obs)[0])
                score += float(reward)
                length += 1
                if terminated or truncated:
                    episodes.append(
                        {
                            "seed": seed,
                            "score": score,
                            "length": length,
                            "terminated": bool(terminated),
                            "truncated": bool(truncated),
                        }
                    )
                    break
    return episodes


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--steps", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("runs/naf-comparison"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    for env_id in ("Pendulum-v1", "MountainCarContinuous-v0"):
        for variant in ("naf", "bnaf", "rb-bnaf", "gb-bnaf"):
            name = f"{env_id}-{variant}"
            print(name, flush=True)
            root = args.out / name
            # MountainCar applies the controlled velocity to position in the same step.
            kwargs: dict[str, Any] = (
                {}
                if env_id == "Pendulum-v1"
                else {"dt": 1.0, "r": 0.1, "g": ((0.0015,), (0.0015,))}
            )
            model = NAF(
                env=env_id,
                variant=variant,
                seed=args.seed,
                tensorboard_log=root,
                **kwargs,
            )
            before = evaluate(model, env_id)
            start = perf_counter()
            model.learn(args.steps)
            seconds = perf_counter() - start
            after = evaluate(model, env_id)
            model.save(root / "model.smq")
            restored = NAF.load(root / "model.smq", env=env_id)
            if (
                restored.num_timesteps != args.steps
                or evaluate(restored, env_id) != after
            ):
                raise RuntimeError(f"Checkpoint mismatch for {name}")
            restored.env.close()
            model.env.close()
            results = {
                "env": env_id,
                "config": asdict(model.config),
                "seed": args.seed,
                "steps": args.steps,
                "seconds": seconds,
                "steps_per_second": args.steps / seconds,
                "jax": jax.__version__,
                "backend": jax.default_backend(),
                "gymnasium": gym.__version__,
                "before": before,
                "after": after,
            }
            (root / "results.json").write_text(
                json.dumps(results, indent=2, allow_nan=False), encoding="utf-8"
            )
            print(
                np.mean([e["score"] for e in after]), args.steps / seconds, flush=True
            )


if __name__ == "__main__":
    main()
