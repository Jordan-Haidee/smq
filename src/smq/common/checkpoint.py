"""Orbax checkpoints for SMQ training state."""

import json
from pathlib import Path
from typing import Any

import jax
import numpy as np
import orbax.checkpoint as ocp


def save_checkpoint(
    path: str | Path, algorithm: str, metadata: dict, state: Any
) -> None:
    directory = Path(path).absolute()
    overwrite = directory.exists()
    if directory.is_symlink() or (overwrite and not (directory / ".smq").is_file()):
        raise FileExistsError(directory)
    arrays = []
    for leaf in jax.tree.leaves(jax.device_get(state)):
        value = np.asarray(leaf)
        if value.dtype.kind not in "biufc":
            raise ValueError("Only numeric arrays are supported")
        arrays.append(value.astype(value.dtype.newbyteorder("="), copy=False))
    header = json.dumps(
        {"format": "smq", "version": 2, "algorithm": algorithm, "metadata": metadata},
        allow_nan=False,
    )
    with ocp.PyTreeCheckpointer() as checkpointer:
        checkpointer.save(
            directory, {"header": header, "arrays": arrays}, force=overwrite
        )
    (directory / ".smq").touch()


def read_checkpoint(path: str | Path, algorithm: str) -> tuple[dict, list[np.ndarray]]:
    with ocp.PyTreeCheckpointer() as checkpointer:
        item = checkpointer.restore(Path(path).absolute())
    header = json.loads(item["header"])
    if (header["format"], header["version"], header["algorithm"]) != (
        "smq",
        2,
        algorithm,
    ):
        raise ValueError("Unsupported SMQ format, version or algorithm")
    return header["metadata"], item["arrays"]


def restore_state(template: Any, arrays: list[np.ndarray]) -> Any:
    leaves, structure = jax.tree.flatten(template)
    restored = []
    for expected, value in zip(leaves, arrays, strict=True):
        if (
            value.shape != expected.shape
            or value.dtype.newbyteorder("=") != expected.dtype
        ):
            raise ValueError("Checkpoint shape or dtype mismatch")
        restored.append(jax.device_put(value.astype(expected.dtype, copy=False)))
    return structure.unflatten(restored)
