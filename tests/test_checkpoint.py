import json

import numpy as np
import pytest

from smq.common.checkpoint import read_checkpoint, restore_state, save_checkpoint


def test_byte_order_and_version(tmp_path):
    path = tmp_path / "test.smq"
    source = np.array([1.0, -4.0], dtype=">f4")
    save_checkpoint(path, "demo", {}, (source,))
    _, arrays = read_checkpoint(path, "demo")
    assert arrays[0].dtype.str == "<f4"
    restored = restore_state((np.zeros(2, np.float32),), arrays)
    np.testing.assert_array_equal(restored[0], source)
    with np.load(path, allow_pickle=False) as archive:
        header = json.loads(archive["header"].tobytes())
    header["version"] = 2
    with path.open("wb") as file:
        np.savez(file, header=np.frombuffer(json.dumps(header).encode(), np.uint8))
    with pytest.raises(ValueError, match="version"):
        read_checkpoint(path, "demo")


def test_reject_objects(tmp_path):
    with pytest.raises(ValueError, match="numeric"):
        save_checkpoint(tmp_path / "bad.smq", "demo", {}, np.array([object()]))
