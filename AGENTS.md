# SMQ Development Guide

SMQ is a pure JAX library for structurally maximizable Q-functions. Use JAX for model computation, automatic differentiation, and training updates. Do not introduce PyTorch, Flax, or other high-level frameworks. Use Gymnasium for environment interaction.

## Documentation

Write all project documentation in English, including this guide, the README, algorithm documentation, and docstrings. Keep algorithm implementation notes in `docs/`.

## Algorithm implementation

1. Before implementing each algorithm, read both the original paper and the corresponding source implementation under `references/`. Current reference directories include `ICNN/`, `NAF/`, `Q3C/`, and `RBF-DQN/`. If either source is missing, identify the missing material and obtain and read it before implementing that algorithm.
2. Compare the paper and source code for Q-function parameterization, action constraints, maximization, training targets, and update order. Document any discrepancies and explain which behavior the implementation follows and why.
3. For each algorithm, record the paper and source paths, map key equations to code, and describe tensor shapes, numerical stability measures, and validation methods.

## Gymnasium compatibility

- Every algorithm must support Gymnasium-compatible environments for training and evaluation. Document the supported observation and action spaces and validate them against `env.observation_space` and `env.action_space`.
- Unpack `env.reset(seed=seed)` as `(observation, info)` and `env.step(action)` as `(next_observation, reward, terminated, truncated, info)`.
- End the episode when either flag is true. Keep the flags separate when computing Q-learning targets. Disable bootstrapping on termination and bootstrap from the final observation on truncation alone.
- Test each algorithm with a compatible environment and cover both termination and truncation.

## Code and tests

- Place library code in `src/smq/`. Prefer relative imports within the package and annotate public interfaces.
- Pass parameters, training state, and random keys explicitly. Keep numerical functions pure and separate environment interaction from JIT-compatible JAX computations.
- Place pytest tests in `tests/`. Use fixed seeds to test batched inputs, action bounds, finite gradients, and training updates. Check maximization against small cases with independently verifiable solutions. Explain tolerances for approximate solvers.

## Project commands

Use uv for all project management and command execution. Run these commands from the repository root.

| Task | Command |
| --- | --- |
| Sync the environment | `uv sync` |
| Add or remove a dependency | `uv add <package>` or `uv remove <package>` |
| Add a development dependency | `uv add --dev <package>` |
| Run tests | `uv run pytest` |
| Lint | `uv run ruff check .` |
| Check formatting | `uv run ruff format --check .` |
| Check types | `uv run ty check` |

Let uv maintain `uv.lock`. Append a test file path to `uv run pytest` to run a focused test suite.
