## Author: added for BFast — particle-to-grid mass assignment (painting) with interlacing.
## BFast is otherwise a grid-based estimator; this module lets a user start from a particle
## catalog (positions + optional weights) and produce the gridded density field that Bk/Pk consume.
## Interlacing (Sefusatti et al. 2016, arXiv:1512.07295) suppresses aliasing by combining two grids
## painted half a cell apart, which is why it requires the particles (it cannot be done post-gridding).
import jax
import jax.numpy as jnp

from .utils import get_kmesh, get_ffts

__all__ = ['paint']


def _bspline_weight(mas_order, d):
    '''
    Cardinal B-spline mass-assignment weight of order `mas_order` (1=NGP, 2=CIC, 3=TSC, 4=PCS),
    evaluated at signed distances `d = g - node` (in cell units) between a particle and a grid node.
    The continuous Fourier transform of this window is sinc(k H / 2)^mas_order, which is exactly what
    `utils.get_mas_kernel` deconvolves, so the painting order must equal the deconvolution `mas_order`.
    '''
    ad = jnp.abs(d)
    if mas_order == 1:  # NGP
        return jnp.ones_like(d)
    elif mas_order == 2:  # CIC
        return jnp.clip(1. - ad, 0., 1.)
    elif mas_order == 3:  # TSC
        return jnp.where(ad <= 0.5, 0.75 - d**2,
                         jnp.where(ad <= 1.5, 0.5 * (1.5 - ad)**2, 0.))
    elif mas_order == 4:  # PCS
        return jnp.where(ad <= 1., 2./3. - d**2 + ad**3 / 2.,
                         jnp.where(ad <= 2., (2. - ad)**3 / 6., 0.))
    else:
        raise ValueError(f"Unsupported mas_order={mas_order}. Painting supports 1 (NGP), 2 (CIC), 3 (TSC), 4 (PCS).")


def _assign(g, res, mas_order, wgt, dim):
    '''
    Scatter-assign particles at continuous grid coordinates `g` (shape (N, dim), in cell units) onto a
    periodic res**dim grid using a mass-assignment scheme of order `mas_order`, with per-particle weights `wgt`.

    The stencil base node depends on the parity of the order: odd orders (NGP, TSC) center the window on a
    node (`round`), even orders (CIC, PCS) center it between nodes (`floor`). This is the standard centering
    that makes the assignment window symmetric and its FT a real sinc^mas_order.
    '''
    p = mas_order
    if p % 2 == 1:
        base = jnp.round(g).astype(jnp.int32)
        offsets = jnp.arange(p) - (p - 1) // 2
    else:
        base = jnp.floor(g).astype(jnp.int32)
        offsets = jnp.arange(p) - (p // 2 - 1)

    nodes = base[..., None] + offsets               # (N, dim, p) integer node indices per axis
    d = g[..., None] - nodes                         # (N, dim, p) signed distance node -> particle
    w = _bspline_weight(p, d)                        # (N, dim, p) per-axis weights
    nodes = jnp.mod(nodes, res)                      # periodic wrap

    # Outer-product the per-axis weights/indices into the p**dim stencil (separable B-splines).
    N = g.shape[0]
    stencil_w = wgt.reshape((N,) + (1,) * dim)       # (N, 1, ..., 1)
    flat_idx = jnp.zeros((N,) + (p,) * dim, dtype=jnp.int32)
    for axis in range(dim):
        shape = (N,) + tuple(p if a == axis else 1 for a in range(dim))
        stencil_w = stencil_w * w[:, axis, :].reshape(shape)
        flat_idx = flat_idx * res + nodes[:, axis, :].reshape(shape)

    grid = jnp.zeros((res**dim,), dtype=g.dtype)
    grid = grid.at[flat_idx.reshape(-1)].add(stencil_w.reshape(-1))
    return grid.reshape((res,) * dim)


def paint(positions, boxsize, res, mas_order=2, weights=None,
          interlacing=False, overdensity=True, sharding=None):
    '''
    Paint a particle catalog onto a periodic res**dim grid, with optional interlacing.

    Parameters
    ----------
    positions : jax.Array
        Particle positions of shape (N, dim) in the same units as `boxsize`, in [0, boxsize). dim is 1, 2 or 3.
    boxsize : float
        Physical side length of the (cubic) box.
    res : int
        Grid resolution per dimension (the output grid has shape (res,)*dim).
    mas_order : int, optional
        Mass assignment scheme order: 1 (NGP), 2 (CIC, default), 3 (TSC), 4 (PCS). The same value must be
        passed as `mas_order` to Bk/Pk so that the window is deconvolved consistently.
    weights : jax.Array or None, optional
        Optional per-particle weights of shape (N,). Default None (unit weights).
    interlacing : bool, optional
        If True (default False), also paint a second grid from positions shifted by half a cell and combine
        the two in Fourier space to suppress aliasing (Sefusatti et al. 2016). The returned field is real.
    overdensity : bool, optional
        If True (default), return the overdensity delta = grid/mean(grid) - 1. If False, return the raw
        (weighted) number-count grid.
    sharding : jax.sharding.NamedSharding or None, optional
        Sharding for the FFTs used by interlacing (3D only). The scatter-assignment itself is not sharded;
        for multi-device use, paint unsharded and then shard the resulting field before the estimator.

    Returns
    -------
    jax.Array
        The painted real-space field of shape (res,)*dim, ready to pass to Bk/Pk with the same `mas_order`.
    '''
    dim = positions.shape[-1]
    g = positions * (res / boxsize)
    wgt = jnp.ones(positions.shape[0], dtype=g.dtype) if weights is None else weights.astype(g.dtype)

    g0 = _assign(g, res, mas_order, wgt, dim)

    if interlacing:
        rfftn, irfftn = get_ffts(dim, sharding)
        gs = _assign(g + 0.5, res, mas_order, wgt, dim)            # second grid, shifted +0.5 cell
        Q = get_kmesh(dim, res).sum(0)                            # sum of integer frequencies over axes
        phase = jnp.exp(1j * jnp.pi * Q / res)                    # k * H/2 = pi * q / res
        grid = irfftn(0.5 * (rfftn(g0) + phase * rfftn(gs)))      # real, de-aliased field
    else:
        grid = g0

    if overdensity:
        grid = grid / grid.mean() - 1.

    return grid


paint.jit = jax.jit(paint, static_argnames=('res', 'mas_order', 'interlacing', 'overdensity', 'sharding'))
