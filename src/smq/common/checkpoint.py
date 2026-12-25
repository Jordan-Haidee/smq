"""SMQ v1: UTF-8 JSON metadata and numeric arrays in a single NPZ archive."""

import json
from pathlib import Path
from typing import Any

import jax
import numpy as np


def save_checkpoint(
    path: str | Path, algorithm: str, metadata: dict, state: Any
) -> None:
    leaves = jax.tree.leaves(state)
    arrays = {}
    for i, leaf in enumerate(leaves):
        value = np.asarray(leaf)
        if value.dtype.kind not in "biufc":
            raise ValueError("Only numeric arrays are supported")
        arrays[f"leaf_{i}"] = value.astype(value.dtype.newbyteorder("<"), copy=False)
    header = json.dumps(
        {"format": "smq", "version": 1, "algorithm": algorithm, "metadata": metadata},
        allow_nan=False,
    ).encode()
    with Path(path).open("wb") as file:
        np.savez(
            file, header=np.frombuffer(header, np.uint8), allow_pickle=False, **arrays
        )


def read_checkpoint(path: str | Path, algorithm: str) -> tuple[dict, list[np.ndarray]]:
    with np.load(path, allow_pickle=False) as archive:
        header = json.loads(archive["header"].tobytes().decode())
        if (header["format"], header["version"], header["algorithm"]) != (
            "smq",
            1,
            algorithm,
        ):
            raise ValueError("Unsupported SMQ format, version or algorithm")
        return header["metadata"], [
            archive[f"leaf_{i}"] for i in range(len(archive.files) - 1)
        ]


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
