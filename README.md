# SMQ

## Development

After cloning, run `uv sync` and `uv run prek install` once per checkout.
Before each commit, Ruff applies safe lint fixes and formats staged Python
files. Then ty checks the whole project. If a hook edits files, review and
stage the fixes before retrying the commit. Run `uv run prek run --all-files`
to check all tracked files.

## Quick start

Pure JAX implementations of structurally maximizable Q-functions for Gymnasium.

Run `uv sync` from the repository root. Q3C defaults to Pendulum-v1 and accepts a Gymnasium ID or a single environment with vector floating-point Box observations and finite vector floating-point Box actions.

```python
from smq import Q3C

model = Q3C("MlpPolicy", "Pendulum-v1", seed=0, tensorboard_log="runs")
model.learn(total_timesteps=50_000)
model.save("pendulum.smq")
model.env.close()

loaded = Q3C.load("pendulum.smq")
obs, _ = loaded.env.reset(seed=100)
action, _ = loaded.predict(obs, deterministic=True)
loaded.env.close()
```

Pass training options such as `batch_size=64`, `hidden_sizes=(400, 300)`, `num_control_points=5`, `k=3` or `gradient_steps=2` directly to Q3C. See [Config](src/smq/q3c/core.py) for defaults. Predict accepts one observation or a batch. Set deterministic to False for Gaussian exploration.

Run `uv run python benchmarks/pendulum.py` for the [benchmark](docs/q3c.md). It writes runs/pendulum.smq and TensorBoard events under runs/Q3C. View them with `uv run tensorboard --logdir runs/Q3C`. Use a fresh log directory or a distinct tb_log_name in learn for independent runs.

Run `uv run pytest` for tests. See [SMQ checkpoints](docs/checkpoints.md) for portability and continuation semantics.
