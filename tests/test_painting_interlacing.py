"""
Tests for the particle-to-grid painter (NGP/CIC/TSC/PCS) and interlacing.

Run with:  python -m pytest tests/test_painting_interlacing.py -v
"""
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import pytest

import BFast
from BFast.core.painting import paint


def random_positions(n, boxsize, dim=3, seed=0):
    key = jax.random.PRNGKey(seed)
    return jax.random.uniform(key, (n, dim)) * boxsize


@pytest.mark.parametrize("mas_order", [1, 2, 3, 4])
@pytest.mark.parametrize("dim", [1, 2, 3])
def test_mass_conservation(mas_order, dim):
    """Each assignment order conserves total mass: sum(grid) == sum(weights)."""
    boxsize, res, n = 100.0, 16, 500
    pos = random_positions(n, boxsize, dim=dim, seed=1)
    grid = paint(pos, boxsize, res, mas_order=mas_order, overdensity=False)
    assert grid.shape == (res,) * dim
    assert jnp.allclose(grid.sum(), float(n), rtol=1e-10, atol=1e-8)

    # weighted
    w = jax.random.uniform(jax.random.PRNGKey(2), (n,)) + 0.5
    gridw = paint(pos, boxsize, res, mas_order=mas_order, weights=w, overdensity=False)
    assert jnp.allclose(gridw.sum(), float(w.sum()), rtol=1e-10, atol=1e-8)


def test_ngp_matches_reference():
    """NGP (order 1) places each particle in the nearest cell: matches a round()-based count."""
    boxsize, res, n = 50.0, 12, 400
    pos = random_positions(n, boxsize, dim=3, seed=3)
    grid = np.asarray(paint(pos, boxsize, res, mas_order=1, overdensity=False))

    g = np.asarray(pos) * (res / boxsize)
    idx = np.mod(np.round(g).astype(int), res)
    ref = np.zeros((res, res, res))
    np.add.at(ref, (idx[:, 0], idx[:, 1], idx[:, 2]), 1.0)
    assert np.allclose(grid, ref)


def test_cic_hand_check():
    """A single particle at grid coords (2.25, 3.0, 1.75) splits over the expected 4 CIC cells."""
    res = 8
    boxsize = float(res)  # so grid coords == physical coords
    pos = jnp.array([[2.25, 3.0, 1.75]])
    grid = np.asarray(paint(pos, boxsize, res, mas_order=2, overdensity=False))

    expected = {
        (2, 3, 1): 0.75 * 1.0 * 0.25,
        (2, 3, 2): 0.75 * 1.0 * 0.75,
        (3, 3, 1): 0.25 * 1.0 * 0.25,
        (3, 3, 2): 0.25 * 1.0 * 0.75,
    }
    for cell, w in expected.items():
        assert np.isclose(grid[cell], w), (cell, grid[cell], w)
    assert np.isclose(grid.sum(), 1.0)
    # only the 4 expected cells are nonzero
    assert np.count_nonzero(grid) == 4


@pytest.mark.parametrize("interlacing", [False, True])
def test_pk_positions_matches_painted_field(interlacing):
    """Pk(positions=...) must equal Pk(field=paint(...)) — wiring/consistency check."""
    boxsize, res, n = 200.0, 16, 2000
    pos = random_positions(n, boxsize, dim=3, seed=4)
    bin_edges = jnp.arange(1, res // 2)

    field = paint(pos, boxsize, res, mas_order=2, interlacing=interlacing, overdensity=True)
    via_field = BFast.Pk(field, boxsize, bin_edges, mas_order=2)
    via_pos = BFast.Pk(positions=pos, boxsize=boxsize, bin_edges=bin_edges, res=res,
                       mas_order=2, interlacing=interlacing)
    assert jnp.allclose(via_field["Pk0"], via_pos["Pk0"], rtol=1e-6, atol=1e-8)


def test_interlacing_field_is_real_and_preserves_mean():
    """The interlaced (combined) field is real and preserves the mean (k=0 mode)."""
    boxsize, res, n = 100.0, 16, 1000
    pos = random_positions(n, boxsize, dim=3, seed=5)
    g0 = paint(pos, boxsize, res, mas_order=2, overdensity=False)
    gi = paint(pos, boxsize, res, mas_order=2, interlacing=True, overdensity=False)
    assert jnp.isrealobj(gi)
    assert jnp.allclose(gi.mean(), g0.mean(), rtol=1e-10, atol=1e-8)


def test_bk_interlacing_requires_positions():
    """interlacing=True with a pre-gridded field must raise."""
    boxsize, res = 100.0, 16
    field = jnp.zeros((res, res, res))
    bin_edges = jnp.arange(1, res // 3)
    with pytest.raises(AssertionError):
        BFast.Bk(field, boxsize, bin_edges, interlacing=True)
    with pytest.raises(AssertionError):
        BFast.Pk(field, boxsize, bin_edges, interlacing=True)


def test_interlacing_reduces_aliasing_and_locks_sign():
    """
    Decisive test. For a uniform random catalog the true power spectrum is white shot noise
    P_shot = boxsize**dim / N. Aliasing biases the measured P(k) near the Nyquist frequency; correct
    interlacing flattens it back toward P_shot. With the WRONG phase sign interlacing would make the
    high-k bias worse, so asserting that interlacing reduces the deviation also locks the sign.
    """
    boxsize, res, n = 250.0, 24, 60000
    dim = 3
    pos = random_positions(n, boxsize, dim=dim, seed=7)
    bin_edges = jnp.arange(1, res // 2)
    p_shot = boxsize**dim / n

    no_il = BFast.Pk(positions=pos, boxsize=boxsize, bin_edges=bin_edges, res=res, mas_order=2, interlacing=False)
    il = BFast.Pk(positions=pos, boxsize=boxsize, bin_edges=bin_edges, res=res, mas_order=2, interlacing=True)

    # deviation from flat shot noise in the upper-k half of the bins
    k = np.asarray(no_il["k"])
    upper = k > 0.5 * k.max()
    dev_no_il = np.mean(np.abs(np.asarray(no_il["Pk0"])[upper] / p_shot - 1.0))
    dev_il = np.mean(np.abs(np.asarray(il["Pk0"])[upper] / p_shot - 1.0))
    assert dev_il < dev_no_il, (dev_il, dev_no_il)
