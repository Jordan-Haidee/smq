import jax
import jax.numpy as j
import numpy as np
import pytest

from smq import ICNN, NAF, RBFDQN
from smq.icnn import policies as icnn
from smq.icnn.icnn import update as icnn_update
from smq.naf import policies as naf
from smq.naf.naf import update as naf_update


@pytest.mark.parametrize("algo", [NAF, ICNN, RBFDQN])
def test_training(algo, tmp_path):
    model = algo(
        seed=42,
        learning_starts=2,
        batch_size=4,
        buffer_size=16,
        gradient_steps=2,
        hidden_sizes=(8, 8),
    )
    initial = model.state
    model.learn(8)
    assert int(model.state.count) == 12
    for old, new in [
        (initial.params, model.state.params),
        (initial.target, model.state.target),
    ]:
        assert any(
            not np.array_equal(a, b)
            for a, b in zip(jax.tree.leaves(old), jax.tree.leaves(new))
        )
        if algo is ICNN:
            assert all((layer["positive"] >= 0).all() for layer in new[1:])
    path = tmp_path / "model.smq"
    model.save(path)
    copy = algo.load(path)
    jax.tree.map(np.testing.assert_array_equal, model.state, copy.state)
    x = np.ones((3, 3), np.float32)
    np.testing.assert_array_equal(model.predict(x)[0], copy.predict(x)[0])
    copy.learn(1)
    assert int(copy.state.count) == 14
    model.env.close()
    copy.env.close()


@pytest.mark.parametrize("core", [naf, icnn])
@pytest.mark.parametrize("dim", [1, 2])
def test_greedy(core, dim):
    c = core.Config(hidden_sizes=(8, 8))
    p = core.initialize(c, 3, dim, 11).params
    x = j.array([[1.0, 0.0, -0.2], [0.2, -0.4, 1.0]])
    u = core.action(c, p, x)
    assert u.shape == (2, dim) and j.all(j.abs(u) <= 1)
    q = core.q_value
    grads = jax.grad(lambda p: q(p, x, u + 0.01).sum())(p)
    assert all(np.isfinite(g).all() for g in jax.tree.leaves(grads))
    if core is naf:
        np.testing.assert_allclose(q(p, x, u), naf.maximum(c, p, x))
        assert j.all(q(p, x, u) > q(p, x, u + 0.1))
    else:
        assert j.all(q(p, x, u * 0) >= (q(p, x, u) + q(p, x, -u)) / 2 - 1e-6)
    grid = j.linspace(-1, 1, 1001 if dim == 1 else 81)
    points = j.stack(j.meshgrid(*([grid] * dim)), axis=-1).reshape(-1, dim)
    best = jax.vmap(lambda a: q(p, x, j.broadcast_to(a, u.shape)))(points).max(0)
    # Allow finite Adam iterations in 2D and float32 rounding in 1D.
    tol = 0.005 if dim == 2 else 2e-6
    assert j.all(q(p, x, u) >= best - tol)


@pytest.mark.parametrize("core", [naf, icnn])
def test_backup(core):
    c = core.Config(hidden_sizes=(8,), gamma=0.5)
    s = core.initialize(c, 3, 1, 3)
    x = j.ones((2, 3))
    u = j.zeros((2, 1))
    y = x * 2
    r = j.ones(2)
    batches = tuple(a[None] for a in (x, u, r, y, j.array([True, False])))

    update = naf_update if core is naf else icnn_update
    new, loss = update(c, s, batches)
    expected = r.at[1].add(0.5 * core.maximum(c, s.target, y)[1])
    np.testing.assert_allclose(
        loss, j.mean((core.q_value(s.params, x, u) - expected) ** 2), atol=1e-5
    )
    for online, target, old in zip(
        *map(jax.tree.leaves, (new.params, new.target, s.target))
    ):
        np.testing.assert_allclose(target, old + c.tau * (online - old), atol=1e-6)
