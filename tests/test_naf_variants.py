from dataclasses import replace

import jax
import jax.numpy as j
import numpy as np
import pytest

from smq import NAF
from smq.naf import policies as naf
from smq.naf.naf import update


@pytest.mark.parametrize(
    "variant,heads,k", [("bnaf", 3, 0.5), ("rb-bnaf", 2, 0.25), ("gb-bnaf", 1, 0.25)]
)
def test_bounded_update(variant, heads, k):
    c = naf.Config(
        variant=variant, hidden_sizes=(1,), dt=0.25, r=1.0, g=((4.0,),), gamma=0.5
    )
    state = naf.initialize(c, 1, 1, 7)
    assert len(state.params) == heads

    # V(x)=relu(x+1), so the GB vertex is 4/(2*1)=2 at x=0.
    def net(w, b):
        return ((j.ones((1, 1)), j.ones(1)), (j.array([[w]]), j.array([b])))

    p = (net(1.0, 0.0), net(0.0, 2.0), net(0.0, 0.0))[:heads]
    state = replace(state, params=p, target=p)
    x = j.zeros((2, 1))
    u = j.array([[-1.0], [0.0]])
    best = naf.action(c, p, x)
    np.testing.assert_array_equal(best, j.ones_like(x))
    np.testing.assert_array_equal(naf.q_value(p, x, best, c), j.ones(2))
    # Squared distances to 2 minus the constrained minimum of 1.
    q = 1 - k * np.array([8.0, 3.0])
    np.testing.assert_allclose(naf.q_value(p, x, u, c), q)
    batch = tuple(a[None] for a in (x, u, j.ones(2), x + 1, j.array([False, True])))
    new, loss = update(c, state, batch)
    np.testing.assert_allclose(loss, np.mean((q - [2, 1]) ** 2))
    np.testing.assert_allclose(new.params[0][-1][1], c.learning_rate, rtol=2e-5)
    assert all(np.isfinite(a).all() for a in jax.tree.leaves(new))
    if variant == "gb-bnaf":
        grad = jax.grad(lambda params: naf.q_value(params, x, u, c).sum())(p)
        np.testing.assert_allclose(grad[0][-1][0], [[2.0]])


@pytest.mark.parametrize("variant", ["bnaf", "rb-bnaf", "gb-bnaf"])
def test_variant_checkpoint(variant, tmp_path):
    model = NAF(
        variant=variant,
        hidden_sizes=(8,),
        learning_starts=1,
        batch_size=2,
        buffer_size=8,
    )
    model.learn(4)
    path = tmp_path / "model.smq"
    model.save(path)
    other = NAF.load(path)
    assert other.config == model.config
    x = np.zeros((2, 3), np.float32)
    np.testing.assert_array_equal(model.predict(x)[0], other.predict(x)[0])
    model.env.close()
    other.env.close()


def test_variant_validation():
    with pytest.raises(ValueError, match="variant"):
        NAF(variant="unknown")
    with pytest.raises(ValueError, match="positive"):
        NAF(variant="rb-bnaf", r=0)
    with pytest.raises(ValueError, match="shape"):
        naf.initialize(naf.Config(variant="gb-bnaf"), 2, 1, 0)


@pytest.mark.parametrize("variant", ["bnaf", "rb-bnaf", "gb-bnaf"])
def test_vector_box(variant):
    c = naf.Config(variant=variant, g=((1.0, 0.0), (0.0, 1.0)), hidden_sizes=(8,))
    p = naf.initialize(c, 2, 2, 11).params
    x = j.array([[0.0, 0.0], [1.0, -1.0]])
    u = naf.action(c, p, x)
    assert j.all(j.abs(u) <= 1)
    assert u[0, 0] != u[0, 1]
    grid = j.linspace(-1, 1, 41)
    candidates = j.stack(j.meshgrid(grid, grid), axis=-1).reshape(-1, 2)
    values = jax.vmap(lambda a: naf.q_value(p, x, j.broadcast_to(a, u.shape), c))(
        candidates
    )
    best = naf.q_value(p, x, u, c)
    np.testing.assert_allclose(best, naf.maximum(c, p, x), atol=1e-6)
    assert j.all(values <= best + 1e-6)
