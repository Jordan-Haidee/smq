# SMQ

## Development

After cloning, run `uv sync` and `uv run prek install` once per checkout.
Before each commit, Ruff applies safe lint fixes and formats staged Python
files. Then ty checks the whole project. If a hook edits files, review and
stage the fixes before retrying the commit. Run `uv run prek run --all-files`
to check all tracked files.

## Quick start

SMQ implements structurally maximizable Q-functions for Gymnasium with pure JAX training loops, Optax optimizers and Orbax checkpoints.

Run `uv sync` from the repository root. Q3C, NAF, ICNN and RBFDQN default to Pendulum-v1 and accept a Gymnasium ID or a single environment with vector floating-point Box observations and finite vector floating-point Box actions.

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

Use `NAF(variant="bnaf")` to select bounded NAF. Available variants are `naf` (default), `bnaf`, `rb-bnaf` and `gb-bnaf`.

Swap Q3C for NAF, ICNN or [RBFDQN](docs/rbfdqn.md) in the example above. See [NAF and ICNN](docs/naf-icnn.md) for implementation details and benchmarks.

Pass training options such as `batch_size=64`, `hidden_sizes=(400, 300)`, `num_control_points=5`, `k=3` or `gradient_steps=2` directly to Q3C. See [Config](src/smq/q3c/policies.py) for defaults. Predict accepts one observation or a batch. Set deterministic to False for Gaussian exploration.

Run `uv run python benchmarks/pendulum.py` for the [benchmark](docs/q3c.md). It writes the checkpoint directory `runs/pendulum.smq` and TensorBoard events under runs/Q3C. View them with `uv run tensorboard --logdir runs/Q3C`. Use a fresh log directory or a distinct tb_log_name in learn for independent runs.

Run `uv run pytest` for tests. See [SMQ checkpoints](docs/checkpoints.md) for portability and continuation semantics.

See the [100,000-step Pendulum-v1 and MountainCarContinuous-v0 benchmarks](docs/benchmarks.md) for results across all four agents.

## Package structure

SMQ follows the algorithm and policy separation in Stable-Baselines3.
Use `references/stable-baselines3/stable_baselines3/` only for code organization and comment style. Each SMQ algorithm follows its own paper and corresponding source implementation.

- `smq/algorithms/base_class.py` handles spaces, prediction and checkpoints.
- `smq/algorithms/off_policy_algorithm.py` collects transitions, samples replay and calls each agent's `train` method. The ring buffer lives in `buffers.py`.
- `smq/algorithms/q_learning.py` shares the single-critic JAX update across NAF, ICNN and RBFDQN. Q3C defines its own twin-critic update.
- Each algorithm package pairs `policies.py` with its training module, e.g. `naf/naf.py`. Policies receive explicit parameters and return normalized actions.
- `smq/common/` contains algorithm-independent logging and checkpoint utilities.
