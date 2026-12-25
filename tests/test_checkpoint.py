import json

import numpy as np
import orbax.checkpoint as ocp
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
    with ocp.PyTreeCheckpointer() as checkpointer:
        item = checkpointer.restore(path)
        header = json.loads(item["header"])
        header["version"] = 99
        item["header"] = json.dumps(header)
        checkpointer.save(path, item, force=True)
    with pytest.raises(ValueError, match="version"):
        read_checkpoint(path, "demo")


def test_reject_objects(tmp_path):
    with pytest.raises(ValueError, match="numeric"):
        save_checkpoint(tmp_path / "bad.smq", "demo", {}, np.array([object()]))


def test_overwrite_only_smq_directory(tmp_path):
    path = tmp_path / "model.smq"
    state = (np.ones(2),)
    with pytest.raises(FileExistsError):
        save_checkpoint(tmp_path, "demo", {}, state)
    save_checkpoint(path, "demo", {}, state)
    save_checkpoint(path, "demo", {"step": 2}, state)
    assert read_checkpoint(path, "demo")[0] == {"step": 2}
