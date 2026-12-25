# SMQ Development Guide

SMQ is a JAX library for structurally maximizable Q-functions. Keep the numerical core of each algorithm loop in pure JAX, including model computation, action maximization, target construction, differentiation, and parameter updates. Do not introduce PyTorch, Flax, or other high-level model frameworks.

- You may use Optax to construct optimizers. Build the optimizer outside the loop and pass its state explicitly through the pure, JIT-compatible update function.
- You may use Orbax Checkpoint to save and restore models and training state. Keep checkpoint I/O outside the numerical loop.
- Use Gymnasium for environment interaction outside JIT-compiled computations.

## Documentation

Write all project documentation in English, including this guide, the README, algorithm documentation, and docstrings. Keep algorithm implementation notes in `docs/`.

## Algorithm implementation

- Use `references/stable-baselines3/` only for code organization and comment style. Never use its algorithm implementations as references for SMQ. Derive Q-function structure, action maximization, losses, targets and update order from each algorithm's original paper and corresponding source code.

- Default to Gymnasium Pendulum-v1 for every algorithm, including examples, tests and training benchmarks. Allow explicit environment overrides.
- Maximize JAX training throughput. JIT the numerical update, vectorize independent computations with vmap or batched operations, and use lax.scan or lax.fori_loop for repeated device-side work where appropriate. Minimize host transfers, synchronization and recompilation. Measure performance on the target hardware and verify numerical correctness.

1. Before implementing each algorithm, read both the original paper and the corresponding source implementation under `references/`. Current reference directories include `ICNN/`, `NAF/`, `Q3C/`, and `RBF-DQN/`. If either source is missing, identify the missing material and obtain and read it before implementing that algorithm.
2. Compare the paper and source code for Q-function parameterization, action constraints, maximization, training targets, and update order. Document any discrepancies and explain which behavior the implementation follows and why.
3. For each algorithm, record the paper and source paths, map key equations to code, and describe tensor shapes, numerical stability measures, and validation methods.
4. Trace the reference implementation through its helpers and experiment configuration. Check implicit defaults including weight and bias initialization, action scaling, exploration, clipping, schedules and target synchronization. Document deliberate deviations and identify any substitute reference implementation.
5. Test the actual training update against an independently calculated small example. Include zero inputs, ties or coincident candidates where applicable, and verify that initialization avoids unintended symmetry. Exercise replay with reused observation arrays and all four combinations of termination and truncation. Reproduce suspected bugs with failing tests before fixing them and rerun the affected benchmarks.

## Gymnasium compatibility

- Every algorithm must support Gymnasium-compatible environments for training and evaluation. Document the supported observation and action spaces and validate them against `env.observation_space` and `env.action_space`.
- Unpack `env.reset(seed=seed)` as `(observation, info)` and `env.step(action)` as `(next_observation, reward, terminated, truncated, info)`.
- End the episode when either flag is true. Keep the flags separate when computing Q-learning targets. Disable bootstrapping on termination and bootstrap from the final observation on truncation alone.
- Test each algorithm with a compatible environment and cover both termination and truncation.

## Package layout and comments

- Give each algorithm its own package under `src/smq/<algorithm>/`, for example `src/smq/q3c/`. Export its public class from the package and from `smq`.
- Keep algorithm-independent utilities such as logging and checkpoints in `src/smq/common/`. Put shared training infrastructure in `src/smq/algorithms/`. Keep algorithm-specific logic and defaults in the algorithm package.
- Follow the Stable-Baselines3 style of short English comments at the key steps of each algorithm. Explain the principle or reason behind non-obvious choices such as maximization, target construction, gradient flow and update order. Avoid narrating obvious operations. Keep derivations in `docs/`.

## Code and tests

- Place library code in `src/smq/`. Prefer relative imports within the package and annotate public interfaces.
- Pass parameters, training state, and random keys explicitly. Keep numerical functions pure and separate environment interaction from JIT-compatible JAX computations.
- Place pytest tests in `tests/`. Use fixed seeds to test batched inputs, action bounds, finite gradients, and training updates. Check maximization against small cases with independently verifiable solutions. Explain tolerances for approximate solvers.

## Project commands

Use uv for all project management and command execution. Run these commands from the repository root.

| Task | Command |
| --- | --- |
| Sync the environment | `uv sync` |
| Install Git hooks after cloning | `uv run prek install` |
| Run all pre-commit checks | `uv run prek run --all-files` |
| Add or remove a dependency | `uv add <package>` or `uv remove <package>` |
| Add a development dependency | `uv add --dev <package>` |
| Run tests | `uv run pytest` |
| Lint | `uv run ruff check .` |
| Check formatting | `uv run ruff format --check .` |
| Check types | `uv run ty check` |

Let uv maintain `uv.lock`. Append a test file path to `uv run pytest` to run a focused test suite.
