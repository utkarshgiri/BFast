"""
Tests for the redshift-space bispectrum multipoles (Scoccimarro 2015 estimator).

Run with:  python -m pytest tests/test_bispectrum_multipoles.py -v
"""
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import pytest

import BFast
from BFast.core.bispectrum import get_triangles


def make_field(res=32, seed=0):
    key = jax.random.PRNGKey(seed)
    return jax.random.normal(key, (res, res, res))


def reference_multipoles(field, boxsize, bin_edges, los_axis):
    """
    Independent, brute-force reference implementation of the Scoccimarro (2015)
    bispectrum multipole estimator. Uses plain jnp.fft (no jax.lax.scan, no
    field-reuse logic) so that it is a genuine cross-check of the leg assignment
    and Legendre weighting in BFast.core.bispectrum.
    """
    res = field.shape[0]
    dim = 3
    V_cell = (boxsize / res) ** dim

    # integer wavevector grid matching jnp.rfftn output
    kx = np.fft.fftfreq(res, 1 / res)
    kz = np.fft.rfftfreq(res, 1 / res)
    KX, KY, KZ = np.meshgrid(kx, kx, kz, indexing="ij")
    kmag = np.sqrt(KX**2 + KY**2 + KZ**2)
    klos = [KX, KY, KZ][los_axis]
    with np.errstate(invalid="ignore", divide="ignore"):
        mu2 = np.where(kmag > 0, (klos / np.where(kmag > 0, kmag, 1.0)) ** 2, 0.0)

    legendre = {
        0: np.ones_like(mu2),
        2: (3 * mu2 - 1) / 2,
        4: (35 * mu2**2 - 30 * mu2 + 3) / 8,
    }

    field_k = np.asarray(jnp.fft.rfftn(field))
    ones_k = np.ones_like(field_k)

    edges = np.asarray(bin_edges)
    nbins = len(edges) - 1

    def binned(fk, ell):
        out = []
        for b in range(nbins):
            mask = (kmag >= edges[b]) & (kmag < edges[b + 1])
            out.append(np.fft.irfftn(mask * legendre[ell] * fk, s=(res, res, res)))
        return out

    # unweighted (ell=0) data and norm fields for every bin
    I0 = binned(field_k, 0)
    N0 = binned(ones_k, 0)

    tri = get_triangles(bin_edges, open_triangles=True)
    idx = np.asarray(tri["triangle_indices"])

    out = {}
    for ell in (0, 2, 4):
        Iell = I0 if ell == 0 else binned(field_k, ell)
        Bk = []  # multipoles share the monopole normalization (N0)
        for (i, j, l) in idx:
            num = (Iell[i] * I0[j] * I0[l]).sum() * boxsize**dim * V_cell
            nrm = (N0[i] * N0[j] * N0[l]).sum() * res**dim * res**dim
            Bk.append((2 * ell + 1) * num / nrm)
        out[ell] = np.array(Bk)
    return out


@pytest.fixture(scope="module")
def field():
    return make_field()


@pytest.fixture(scope="module")
def bin_edges():
    return jnp.arange(1, 32 // 3, 2)


def test_monopole_unchanged_by_multipole_flag(field, bin_edges):
    """Requesting multipoles must not change the monopole 'Bk'."""
    r_real = BFast.Bk(field, 1000.0, bin_edges, multipole_axis=None)
    r_rsd = BFast.Bk(field, 1000.0, bin_edges, multipole_axis=2)
    assert jnp.allclose(r_real["Bk"], r_rsd["Bk"], rtol=1e-10, atol=1e-10)
    assert "Bk2" in r_rsd and "Bk4" in r_rsd
    assert "Bk2" not in r_real


@pytest.mark.parametrize("los_axis", [0, 1, 2])
def test_fast_equals_slow(field, bin_edges, los_axis):
    """The fast and slow algorithms must agree for all multipoles."""
    fast = BFast.Bk(field, 1000.0, bin_edges, multipole_axis=los_axis, fast=True)
    slow = BFast.Bk(field, 1000.0, bin_edges, multipole_axis=los_axis, fast=False)
    for key in ("Bk", "Bk2", "Bk4"):
        assert jnp.allclose(fast[key], slow[key], rtol=1e-6, atol=1e-8), key


@pytest.mark.parametrize("los_axis", [0, 1, 2])
def test_matches_bruteforce_reference(field, bin_edges, los_axis):
    """BFast must match the independent brute-force Scoccimarro estimator."""
    res = BFast.Bk(field, 1000.0, bin_edges, multipole_axis=los_axis)
    ref = reference_multipoles(field, 1000.0, bin_edges, los_axis)
    assert jnp.allclose(res["Bk"], ref[0], rtol=1e-6, atol=1e-8)
    assert jnp.allclose(res["Bk2"], ref[2], rtol=1e-6, atol=1e-8)
    assert jnp.allclose(res["Bk4"], ref[4], rtol=1e-6, atol=1e-8)


def test_kaiser_rsd_signal(bin_edges):
    """
    A Kaiser-boosted field (delta_s(k) = (1 + f*mu^2) delta(k)) should produce a
    nonzero, positive quadrupole/hexadecapole signal relative to an isotropic field.
    """
    res = 32
    delta = make_field(res=res, seed=1)
    delta_k = jnp.fft.rfftn(delta)

    kx = jnp.fft.fftfreq(res, 1 / res)
    kz = jnp.fft.rfftfreq(res, 1 / res)
    KX, KY, KZ = jnp.meshgrid(kx, kx, kz, indexing="ij")
    kmag = jnp.sqrt(KX**2 + KY**2 + KZ**2)
    mu2 = jnp.where(kmag > 0, (KZ / jnp.where(kmag > 0, kmag, 1.0)) ** 2, 0.0)

    f = 0.5
    delta_s = jnp.fft.irfftn((1.0 + f * mu2) * delta_k, s=(res, res, res))

    iso = BFast.Bk(delta, 1000.0, bin_edges, multipole_axis=2)
    rsd = BFast.Bk(delta_s, 1000.0, bin_edges, multipole_axis=2)

    # the anisotropic field must have a larger-amplitude quadrupole than the (near-isotropic) input
    assert jnp.mean(jnp.abs(rsd["Bk2"])) > jnp.mean(jnp.abs(iso["Bk2"]))


# ---------------------------------------------------------------------------
# FFT-based effective (triangle-count-weighted) wavenumbers
# ---------------------------------------------------------------------------

def reference_effective_k(field, boxsize, bin_edges):
    """
    Independent brute-force reference for the triangle-count-weighted effective k1,k2,k3,
    using plain jnp.fft (no scan/reuse). For each triangle bin (i,j,l) and side m:
        k_m^eff = sum_x I^|k|(side m) * prod(I^0 other sides) / N_tri * kF
    with I^0 = irfftn(mask), I^|k| = irfftn(|q| * mask), N_tri = sum_x I^0_i I^0_j I^0_l.
    """
    res = field.shape[0]
    kF = 2 * np.pi / boxsize

    kx = np.fft.fftfreq(res, 1 / res)
    kz = np.fft.rfftfreq(res, 1 / res)
    KX, KY, KZ = np.meshgrid(kx, kx, kz, indexing="ij")
    kmag = np.sqrt(KX**2 + KY**2 + KZ**2)

    edges = np.asarray(bin_edges)
    nbins = len(edges) - 1

    def binned(weight):
        out = []
        for b in range(nbins):
            mask = (kmag >= edges[b]) & (kmag < edges[b + 1])
            out.append(np.fft.irfftn(mask * weight, s=(res, res, res)))
        return out

    I0 = binned(np.ones_like(kmag))
    IK = binned(kmag)

    idx = np.asarray(get_triangles(bin_edges, open_triangles=True)["triangle_indices"])
    keff = []
    for (i, j, l) in idx:
        Ntri = (I0[i] * I0[j] * I0[l]).sum()
        k1 = (IK[i] * I0[j] * I0[l]).sum() / Ntri
        k2 = (I0[i] * IK[j] * I0[l]).sum() / Ntri
        k3 = (I0[i] * I0[j] * IK[l]).sum() / Ntri
        keff.append([k1, k2, k3])
    return np.array(keff) * kF


def test_effective_k_default_off(field, bin_edges):
    """Without effective_k, no 'k_eff' key is returned (backward compatible)."""
    r = BFast.Bk(field, 1000.0, bin_edges)
    assert "k_eff" not in r
    r2 = BFast.Bk(field, 1000.0, bin_edges, effective_k=True)
    assert "k_eff" in r2 and r2["k_eff"].shape == (r2["Bk"].shape[0], 3)


def test_effective_k_matches_reference(field, bin_edges):
    """BFast 'k_eff' must match the independent brute-force reference."""
    r = BFast.Bk(field, 1000.0, bin_edges, effective_k=True)
    ref = reference_effective_k(field, 1000.0, bin_edges)
    assert jnp.allclose(r["k_eff"], ref, rtol=1e-6, atol=1e-8)


def test_effective_k_within_bins(field, bin_edges):
    """Each effective k must lie within its bin edges and be independent of the input field."""
    r = BFast.Bk(field, 1000.0, bin_edges, effective_k=True)
    keff = np.asarray(r["k_eff"])
    kF = 2 * np.pi / 1000.0
    edges = np.asarray(bin_edges) * kF
    idx = np.asarray(get_triangles(bin_edges, open_triangles=True)["triangle_indices"])
    for m in range(3):
        lo = edges[idx[:, m]]
        hi = edges[idx[:, m] + 1]
        assert np.all(keff[:, m] >= lo - 1e-6)
        assert np.all(keff[:, m] <= hi + 1e-6)

    # geometry only: independent of the density field
    r2 = BFast.Bk(make_field(seed=7), 1000.0, bin_edges, effective_k=True)
    assert jnp.allclose(r["k_eff"], r2["k_eff"], rtol=1e-10, atol=1e-10)


def test_effective_k_fast_equals_slow(field, bin_edges):
    """The fast and slow algorithms must yield identical effective k."""
    fast = BFast.Bk(field, 1000.0, bin_edges, effective_k=True, fast=True)
    slow = BFast.Bk(field, 1000.0, bin_edges, effective_k=True, fast=False)
    assert jnp.allclose(fast["k_eff"], slow["k_eff"], rtol=1e-6, atol=1e-8)


# ---------------------------------------------------------------------------
# First-principles normalization check for the monopole
# ---------------------------------------------------------------------------

def bruteforce_monopole_normalization(field, boxsize, bin_edges):
    """
    Compute the binned bispectrum monopole B(k1,k2,k3) by directly enumerating closed
    triangles on the Fourier grid, WITHOUT using the irfftn estimator or any of the
    library's internal volume factors. This is a genuine independent check of the
    overall normalization constant.

    Conventions (matching the code): the DFT is delta_q = fftn(field) (unnormalized),
    the continuum mode is delta_tilde(k) = V_cell * delta_q, and the box bispectrum is
    defined via <delta_tilde_1 delta_tilde_2 delta_tilde_3> = V * delta^K_{sum k, 0} * B,
    with V = boxsize**dim, V_cell = (boxsize/res)**dim. Hence for each triangle bin:
        B = V_cell**3 * sum_{closed} delta_q1 delta_q2 delta_q3 / (V * N_closed).
    All index arithmetic is taken mod res (q3 index = -(q1+q2) mod res), which is exactly
    the closed-triangle (delta function) constraint on the periodic grid.
    """
    res = field.shape[0]
    dim = 3
    V = boxsize**dim
    V_cell = (boxsize / res) ** dim

    dfull = np.fft.fftn(np.asarray(field))  # full complex grid, index = freq mod res
    f = np.fft.fftfreq(res, 1 / res)
    FX, FY, FZ = np.meshgrid(f, f, f, indexing="ij")
    kmag_idx = np.sqrt(FX**2 + FY**2 + FZ**2)  # integer-unit |k| at each array index

    edges = np.asarray(bin_edges)
    # array indices belonging to each k-bin
    bin_members = [
        np.argwhere((kmag_idx >= edges[b]) & (kmag_idx < edges[b + 1]))
        for b in range(len(edges) - 1)
    ]

    idx = np.asarray(get_triangles(bin_edges, open_triangles=True)["triangle_indices"])
    out = []
    for (i, j, l) in idx:
        A = bin_members[i]  # (n1, 3) array indices
        B = bin_members[j]  # (n2, 3)
        s = A[:, None, :] + B[None, :, :]          # (n1, n2, 3)
        i3 = (-s) % res                            # q3 = -(q1+q2), mod res
        km3 = kmag_idx[i3[..., 0], i3[..., 1], i3[..., 2]]
        valid = (km3 >= edges[l]) & (km3 < edges[l + 1])
        d1 = dfull[A[:, 0], A[:, 1], A[:, 2]]
        d2 = dfull[B[:, 0], B[:, 1], B[:, 2]]
        d3 = dfull[i3[..., 0], i3[..., 1], i3[..., 2]]
        prod = (d1[:, None] * d2[None, :] * d3) * valid
        n_closed = valid.sum()
        out.append(V_cell**3 * prod.sum().real / (V * n_closed))
    return np.array(out)


def test_progress_does_not_change_results(field, bin_edges):
    """Enabling the progress bar must not alter any returned values (jit on and off)."""
    base = BFast.Bk(field, 1000.0, bin_edges, multipole_axis=2, effective_k=True)
    for jit in (True, False):
        prog = BFast.Bk(field, 1000.0, bin_edges, multipole_axis=2, effective_k=True,
                        progress=True, jit=jit)
        for key in ("Bk", "Bk2", "Bk4", "k_eff", "Pk"):
            assert jnp.allclose(base[key], prog[key], rtol=1e-6, atol=1e-8), (key, jit)


def test_monopole_normalization_first_principles():
    """
    The library monopole must match the direct closed-triangle enumeration, proving the
    overall normalization constant (boxsize**(2*dim) / res**(3*dim)) is exactly correct.
    Uses a small grid so the O(N_modes^2) enumeration is cheap.
    """
    res = 16
    boxsize = 1000.0
    fld = make_field(res=res, seed=3)
    edges = jnp.arange(1, 5)  # bins [1,2), [2,3), [3,4) in units of kF

    lib = BFast.Bk(fld, boxsize, edges)
    ref = bruteforce_monopole_normalization(fld, boxsize, edges)

    # relative agreement on the bispectrum amplitude (atol scaled to the signal level)
    scale = float(jnp.median(jnp.abs(lib["Bk"])))
    assert jnp.allclose(lib["Bk"], ref, rtol=1e-5, atol=1e-6 * scale)
