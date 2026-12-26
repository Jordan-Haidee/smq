"""Measure Pendulum training and warm, device-resident NAF updates."""

from time import perf_counter

import jax
import numpy as np

from smq import NAF
from smq.naf.naf import update


def main() -> None:
    print(jax.devices())
    for variant in ("naf", "bnaf", "rb-bnaf", "gb-bnaf"):
        model = NAF(variant=variant, seed=0)
        start = perf_counter()
        model.learn(10000)
        elapsed = perf_counter() - start
        assert model.replay_buffer is not None
        batches = jax.device_put(model.replay_buffer.sample(model.rng, 64, 32))
        state, loss = jax.block_until_ready(update(model.config, model.state, batches))
        start = perf_counter()
        for _ in range(64):
            state, loss = update(model.config, state, batches)
        jax.block_until_ready((state, loss))
        duration = perf_counter() - start
        if not np.isfinite(float(loss)):
            raise ArithmeticError(variant)
        print(
            f"{variant}  {10000 / elapsed:.0f} env steps/s  {2048 / duration:.0f} updates/s",
            flush=True,
        )
        model.env.close()


if __name__ == "__main__":
    main()
