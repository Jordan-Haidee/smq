# SMQ checkpoint protocol v1

[Shared implementation](../src/smq/common/checkpoint.py)

A .smq file is a single NPZ archive. The header member is a one-dimensional uint8 array containing UTF-8 JSON with format "smq", integer version 1, algorithm identifier and a metadata object. Members leaf_0 through leaf_N are numeric NPY arrays in JAX pytree flatten order with little-endian storage. Both reading and writing disable pickle. No executable classes, paths or device handles are needed.

Each algorithm defines its own stable state template from metadata. Use save_checkpoint to write it, read_checkpoint to check the identifier and version, then restore_state with a fresh template to check leaf count, shapes and native dtypes before device placement. Incompatible changes to leaf order or meaning require a new version or algorithm identifier. Only open trusted files since metadata and arrays can request large allocations.

Q3C stores constructor configuration, observation width, action bounds, seed, environment step count and NumPy generator state. Its state contains online and target critics, first and second Adam moments, optimizer step and JAX key. Each critic tree holds generator then estimator layers in forward order with weights then biases, with both critics stacked on the leading axis.

NAF and ICNN use the same metadata fields. Their state holds one online critic, its target, Adam moments and the optimizer step. Sampling and exploration use the saved NumPy generator. NAF stores value, mean and factor networks in that order. ICNN stores layer dictionaries in forward order.

Supply a compatible environment to load for non-default tasks. Replay and environment state are excluded. Each learn call resets the environment and, for Q3C, extends the cumulative smoothing horizon by the requested steps. An in-memory model keeps replay between calls. A loaded model starts with empty replay and samples with replacement as soon as the cumulative warmup threshold has passed. This supports continued optimization without guaranteeing identical trajectories.
