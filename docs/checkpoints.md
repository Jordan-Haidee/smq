# SMQ checkpoint protocol v2

[Shared implementation](../src/smq/common/checkpoint.py)

Each `.smq` path is an Orbax Checkpoint directory. Copy the entire directory, including its hidden `.smq` marker. Saving again replaces the contents of a marked directory. Keep unrelated files elsewhere. Legacy v1 NPZ files cannot be loaded or overwritten. Choose a fresh path when migrating.

Orbax stores a JSON header with format `smq`, version 2, algorithm name and model metadata, alongside numeric NumPy arrays in JAX pytree leaf order. Host arrays let the loader place the restored state on the current device. The training state includes the full Optax Adam state.

Each algorithm defines its own stable state template from metadata. Use save_checkpoint to write it, read_checkpoint to check the identifier and version, then restore_state with a fresh template to check leaf count, shapes and native dtypes before device placement. Incompatible changes to leaf order or meaning require a new version or algorithm identifier. Only open trusted files since metadata and arrays can request large allocations.

Q3C stores constructor configuration, observation width, action bounds, seed, environment step count and NumPy generator state. Its state contains online and target critics, first and second Adam moments, optimizer step and JAX key. Each critic tree holds generator then estimator layers in forward order with weights then biases, with both critics stacked on the leading axis.

NAF and ICNN use the same metadata fields. Their state holds one online critic, its target, Adam moments and the optimizer step. Sampling and exploration use the saved NumPy generator. NAF stores value, mean and factor networks in that order. ICNN stores layer dictionaries in forward order.

Supply a compatible environment to load for non-default tasks. Replay and environment state are excluded. Each learn call resets the environment and, for Q3C, extends the cumulative smoothing horizon by the requested steps. An in-memory model keeps replay between calls. A loaded model starts with empty replay and samples with replacement as soon as the cumulative warmup threshold has passed. This supports continued optimization without guaranteeing identical trajectories.
