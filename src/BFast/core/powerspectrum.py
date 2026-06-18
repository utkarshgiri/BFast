## Author: Thomas Flöss (University of Vienna), 2025
import jax
import jax.numpy as jnp
from .utils import get_kmag, get_kmesh, get_ffts, get_mas_kernel, shard_3D_array
from .painting import paint

def _powerspectrum_prep(fields : tuple[jax.Array, ...], boxsize : float, bin_edges : jax.Array, mas_order : int,\
        sharding : jax.sharding.NamedSharding | None):
    dim = len(fields[0].shape)
    res = fields[0].shape[0]
    V_cell = (boxsize/res)**dim
    kF = 2*jnp.pi/boxsize
    rfftn, _ = get_ffts(dim, sharding=sharding)

    bin_edges = (1.0 * bin_edges).at[-1].add(-1e-5)

    kmag = get_kmag(dim, res)
    counts, _ = jnp.histogram(kmag, bin_edges, weights=jnp.ones_like(kmag).at[...,1:-1].multiply(2.))
    k_eff, _ = jnp.histogram(kmag, bin_edges, weights=kmag.at[...,1:-1].multiply(2.))

    fields_k = tuple(rfftn(field) / res**(dim/2) for field in fields)
    if mas_order > 0:
        mas_kernel = get_mas_kernel(mas_order, dim, res)
        fields_k = tuple(field_k * mas_kernel for field_k in fields_k)

    return dim, res, V_cell, kF, kmag, counts, k_eff, fields_k, bin_edges

def Pk(field : jax.Array | None = None, boxsize : float | None = None, bin_edges : jax.Array | None = None, mas_order : int = 0, multipole_axis : int | None = None, jit : bool = True, sharded : bool = False,\
       positions : jax.Array | None = None, weights : jax.Array | None = None, res : int | None = None, interlacing : bool = False) -> dict:
    '''
    Computes the power spectrum of density field.
    This high-level function wraps around the low-level `powerspectrum` function, adding options for JIT compilation and sharded computation.

    Parameters
    ----------
    field : jax.Array
        The input density field (can be 1D, 2D, or 3D). Provide either `field` or `positions`.
    boxsize : float
        The physical size of the box in the same units as the density field.
    bin_edges : jax.Array
        The edges of the k-bins (in units of the fundamental mode of the field, kF = 2*pi/boxsize) to use for the power spectrum estimation.
    mas_order : int, optional
        The order of the mass assignment scheme to correct for, e.g. (2, 3, 4 for CIC, TSC, PCS, respectively). Default is 0 (no mass assignment correction).
    multipole_axis : int or None, optional
        If specified, computes the multipole moments of the power spectrum along the given axis (0, 1, or 2 for 3D fields). Default is None (only monopole).
    jit : bool, optional
        If True, JIT-compiles the power spectrum computation for improved performance. Default is True.
    sharded : bool, optional
        If True, shards the input field across available devices for distributed computation (only implemented for 3D fields). Default is False.
    positions : jax.Array or None, optional
        Particle positions of shape (N, dim) in the same units as boxsize. If provided (instead of `field`), the
        density field is painted from the catalog using mass-assignment of order `mas_order` (which must be >= 1),
        and `res` is required. See BFast.paint.
    weights : jax.Array or None, optional
        Optional per-particle weights of shape (N,) used when painting from `positions`. Default None (unit weights).
    res : int or None, optional
        Grid resolution per dimension, required when painting from `positions` (ignored when `field` is given).
    interlacing : bool, optional
        If True (default False), use interlacing (Sefusatti et al. 2016) when painting from `positions` to suppress
        aliasing. Requires `positions` (a pre-gridded `field` cannot be interlaced).

    Returns
    -------
    dict
        A dictionary containing the computed power spectrum components and related information:
        - 'k': The effective k-values for each bin.
        - 'norm': The number of modes in each k-bin.
        - 'Pk0': The monopole moment of the power spectrum.
        - 'Pk2': The quadrupole moment of the power spectrum (if multipole_axis is specified).
        - 'Pk4': The hexadecapole moment of the power spectrum (if multipole_axis is specified).
    '''

    if positions is not None:
        assert field is None, "Provide either `field` or `positions`, not both."
        assert res is not None, "`res` (grid resolution) is required when painting from `positions`."
        assert mas_order >= 1, "Painting from `positions` requires mas_order in 1..4 (NGP/CIC/TSC/PCS); it also sets the deconvolution order."
        field = (paint.jit if jit else paint)(positions, boxsize, res, mas_order=mas_order, weights=weights, interlacing=interlacing, overdensity=True)
    else:
        assert field is not None, "Provide either `field` or `positions`."
        assert not interlacing, "interlacing=True requires `positions`; a pre-gridded `field` cannot be interlaced."
    assert boxsize is not None and bin_edges is not None, "`boxsize` and `bin_edges` are required."

    dim = len(field.shape)
    res = field.shape[0]

    assert bin_edges[-1] <= res//2, "The maximum bin edge must be less than or equal to res/2 in order to avoid aliasing effects."
    assert mas_order >= 0, "MAS order must be non-negative."
    assert multipole_axis is None or (0 <= multipole_axis < dim), "Multipole axis must be None or an integer between 0 and dim-1."

    if sharded:
        assert dim == 3, "Sharded Pk computation is only implemented for 3D fields."
        field = shard_3D_array(field)
        sharding = field.sharding
    else:
        sharding = None

    if jit:
        _P = powerspectrum.jit
    else:
        _P = powerspectrum

    return _P(field, boxsize, bin_edges, mas_order=mas_order, multipole_axis=multipole_axis, sharding=sharding)

def Pk_cross(field_a : jax.Array | None = None, field_b : jax.Array | None = None, boxsize : float | None = None, bin_edges : jax.Array | None = None, mas_order : int = 0, multipole_axis : int | None = None, jit : bool = True, sharded : bool = False,\
             positions_a : jax.Array | None = None, positions_b : jax.Array | None = None, weights_a : jax.Array | None = None, weights_b : jax.Array | None = None, res : int | None = None, interlacing : bool = False) -> dict:
    '''
    Computes the cross power spectrum between two density fields and the normalized cross-correlation.
    This high-level function wraps around the low-level `powerspectrum_cross` function, adding options for JIT compilation and sharded computation.

    Parameters
    ----------
    field_a : jax.Array
        The first input density field (can be 1D, 2D, or 3D). Provide either `field_a`/`field_b` or `positions_a`/`positions_b`.
    field_b : jax.Array
        The second input density field (can be 1D, 2D, or 3D).
    boxsize : float
        The physical size of the box in the same units as the density field.
    bin_edges : jax.Array
        The edges of the k-bins (in units of the fundamental mode of the field, kF = 2*pi/boxsize) to use for the power spectrum estimation.
    mas_order : int, optional
        The order of the mass assignment scheme to correct for, e.g. (2, 3, 4 for CIC, TSC, PCS, respectively). Default is 0 (no mass assignment correction).
    multipole_axis : int or None, optional
        If specified, computes the multipole moments of the cross power spectrum along the given axis (0, 1, or 2 for 3D fields). Default is None (only monopole).
    jit : bool, optional
        If True, JIT-compiles the cross power spectrum computation for improved performance. Default is True.
    sharded : bool, optional
        If True, shards the input fields across available devices for distributed computation (only implemented for 3D fields). Default is False.
    positions_a, positions_b : jax.Array or None, optional
        Particle positions of shape (N, dim) for each tracer. If provided (instead of `field_a`/`field_b`), each field is
        painted from its catalog using mass-assignment of order `mas_order` (which must be >= 1), and `res` is required.
    weights_a, weights_b : jax.Array or None, optional
        Optional per-particle weights of shape (N,) for each tracer, used when painting from positions.
    res : int or None, optional
        Grid resolution per dimension, required when painting from positions.
    interlacing : bool, optional
        If True (default False), use interlacing when painting each field from positions to suppress aliasing.
        Requires the particle-input path.

    Returns
    -------
    dict
        A dictionary containing the computed cross power spectrum components and related information:
        - 'k': The effective k-values for each bin.
        - 'norm': The number of modes in each k-bin.
        - 'Pxy0': The monopole moment of the cross power spectrum.
        - 'Pxy2': The quadrupole moment of the cross power spectrum (if multipole_axis is specified).
        - 'Pxy4': The hexadecapole moment of the cross power spectrum (if multipole_axis is specified).
        - 'r': The normalized cross-correlation, r(k) = Pxy0 / sqrt(Pxx0 * Pyy0).
    '''

    if positions_a is not None or positions_b is not None:
        assert positions_a is not None and positions_b is not None, "Provide both `positions_a` and `positions_b`."
        assert field_a is None and field_b is None, "Provide either fields or positions, not both."
        assert res is not None, "`res` (grid resolution) is required when painting from positions."
        assert mas_order >= 1, "Painting from positions requires mas_order in 1..4 (NGP/CIC/TSC/PCS); it also sets the deconvolution order."
        _paint = paint.jit if jit else paint
        field_a = _paint(positions_a, boxsize, res, mas_order=mas_order, weights=weights_a, interlacing=interlacing, overdensity=True)
        field_b = _paint(positions_b, boxsize, res, mas_order=mas_order, weights=weights_b, interlacing=interlacing, overdensity=True)
    else:
        assert field_a is not None and field_b is not None, "Provide both `field_a` and `field_b` (or both positions)."
        assert not interlacing, "interlacing=True requires positions; pre-gridded fields cannot be interlaced."
    assert boxsize is not None and bin_edges is not None, "`boxsize` and `bin_edges` are required."

    dim = len(field_a.shape)
    res = field_a.shape[0]

    assert field_a.shape == field_b.shape, "Input fields must have the same shape."
    assert bin_edges[-1] <= res//2, "The maximum bin edge must be less than or equal to res/2 in order to avoid aliasing effects."
    assert mas_order >= 0, "MAS order must be non-negative."
    assert multipole_axis is None or (0 <= multipole_axis < dim), "Multipole axis must be None or an integer between 0 and dim-1."

    if sharded:
        assert dim == 3, "Sharded Pk_cross computation is only implemented for 3D fields."
        field_a = shard_3D_array(field_a)
        field_b = shard_3D_array(field_b)
        sharding = field_a.sharding
    else:
        sharding = None

    if jit:
        _P = crosspowerspectrum.jit
    else:
        _P = crosspowerspectrum

    return _P(field_a, field_b, boxsize, bin_edges, mas_order=mas_order, multipole_axis=multipole_axis, sharding=sharding)

def powerspectrum(field : jax.Array, boxsize : float, bin_edges : jax.Array, mas_order : int = 0, multipole_axis : int | None = None,\
       sharding : jax.sharding.NamedSharding | None = None) -> dict:
    '''
    Low-level function to compute the power spectrum of a density field.
    
    Parameters
    ----------
    field : jax.Array
        The input density field (can be 1D, 2D, or 3D).
    boxsize : float
        The physical size of the box in the same units as the density field.
    bin_edges : jax.Array
        The edges of the k-bins (in units of the fundamental mode of the field, kF = 2*pi/boxsize) to use for the power spectrum estimation.
    mas_order : int, optional
        The order of the mass assignment scheme to correct for, e.g. (2, 3, 4 for CIC, TSC, PCS, respectively). Default is 0 (no mass assignment correction).
    multipole_axis : int or None, optional
        If specified, computes the multipole moments of the power spectrum along the given axis (0, 1, or 2 for 3D fields). Default is None (only monopole).
    sharding : jax.sharding.NamedSharding or None, optional
        If specified, uses the given sharding for distributed computation. Default is None (no sharding).
        
    Returns
    -------
    dict
        A dictionary containing the computed power spectrum components and related information:
        - 'k': The effective k-values for each bin.
        - 'norm': The number of modes in each k-bin.
        - 'Pk0': The monopole moment of the power spectrum.
        - 'Pk2': The quadrupole moment of the power spectrum (if multipole_axis is specified).
        - 'Pk4': The hexadecapole moment of the power spectrum (if multipole_axis is specified).
    '''
    
    dim, res, V_cell, kF, kmag, counts, k_eff, (field,), bin_edges = _powerspectrum_prep((field,), boxsize, bin_edges, mas_order, sharding)

    ampl2 = (field*field.conj()).real.at[...,1:-1].multiply(2.)
    Pk0_unnorm, _ = jnp.histogram(kmag, bin_edges, weights=ampl2)
    
    result = {}
    result['norm'] = counts
    result['k'] = k_eff * kF / counts
    result['Pk0'] = Pk0_unnorm / counts * V_cell

    if multipole_axis is not None:
        k_los = get_kmesh(dim, res)[multipole_axis]
        mu2 = (k_los/kmag)**2.
        mu2 = mu2.at[0,0,0].set(0.)
        Pk2_unnorm, _ = jnp.histogram(kmag, bin_edges, weights=ampl2 * (3.*mu2-1.)/2.)
        Pk4_unnorm, _ = jnp.histogram(kmag, bin_edges, weights=ampl2 * (35.*mu2**2. - 30.*mu2 + 3.)/8.)
        result['Pk2'] = 5. * Pk2_unnorm / counts * V_cell
        result['Pk4'] = 9. * Pk4_unnorm / counts * V_cell
    
    return result

def crosspowerspectrum(field_a : jax.Array, field_b : jax.Array, boxsize : float, bin_edges : jax.Array, mas_order : int = 0, multipole_axis : int | None = None, \
                       sharding : jax.sharding.NamedSharding | None = None) -> dict:
    '''
    Low-level function to compute the cross power spectrum between two density fields.

    Parameters
    ----------
    field_a : jax.Array
        The first input density field (can be 1D, 2D, or 3D).
    field_b : jax.Array
        The second input density field (can be 1D, 2D, or 3D).
    boxsize : float
        The physical size of the box in the same units as the density field.
    bin_edges : jax.Array
        The edges of the k-bins (in units of the fundamental mode of the field, kF = 2*pi/boxsize) to use for the power spectrum estimation.
    mas_order : int, optional
        The order of the mass assignment scheme to correct for, e.g. (2, 3, 4 for CIC, TSC, PCS, respectively). Default is 0 (no mass assignment correction).
    multipole_axis : int or None, optional
        If specified, computes the multipole moments of the cross power spectrum along the given axis (0, 1, or 2 for 3D fields). Default is None (only monopole).
    sharding : jax.sharding.NamedSharding or None, optional
        If specified, uses the given sharding for distributed computation. Default is None (no sharding).

    Returns
    -------
    dict
        A dictionary containing the computed cross power spectrum components and related information:
        - 'k': The effective k-values for each bin.
        - 'norm': The number of modes in each k-bin.
        - 'Pxy0': The monopole moment of the cross power spectrum.
        - 'Pxy2': The quadrupole moment of the cross power spectrum (if multipole_axis is specified).
        - 'Pxy4': The hexadecapole moment of the cross power spectrum (if multipole_axis is specified).
        - 'r': The normalized cross-correlation, r(k) = Pxy0 / sqrt(Pxx0 * Pyy0).
    '''

    dim, res, V_cell, kF, kmag, counts, k_eff, (field_a, field_b), bin_edges = _powerspectrum_prep((field_a, field_b), boxsize, bin_edges, mas_order, sharding)

    cross = (field_a * field_b.conj()).real.at[...,1:-1].multiply(2.)
    Pxy0_unnorm, _ = jnp.histogram(kmag, bin_edges, weights=cross)

    ampl2_a = (field_a*field_a.conj()).real.at[...,1:-1].multiply(2.)
    ampl2_b = (field_b*field_b.conj()).real.at[...,1:-1].multiply(2.)
    Pxx0_unnorm, _ = jnp.histogram(kmag, bin_edges, weights=ampl2_a)
    Pyy0_unnorm, _ = jnp.histogram(kmag, bin_edges, weights=ampl2_b)

    Pxy0 = Pxy0_unnorm / counts * V_cell
    Pxx0 = Pxx0_unnorm / counts * V_cell
    Pyy0 = Pyy0_unnorm / counts * V_cell

    denom = jnp.sqrt(Pxx0 * Pyy0)
    r = jnp.where(denom > 0, Pxy0 / denom, 0.)

    result = {}
    result['norm'] = counts
    result['k'] = k_eff * kF / counts
    result['Pxy0'] = Pxy0
    result['r'] = r

    if multipole_axis is not None:
        k_los = get_kmesh(dim, res)[multipole_axis]
        mu2 = (k_los/kmag)**2.
        mu2 = mu2.at[0,0,0].set(0.)
        Pxy2_unnorm, _ = jnp.histogram(kmag, bin_edges, weights=cross * (3.*mu2-1.)/2.)
        Pxy4_unnorm, _ = jnp.histogram(kmag, bin_edges, weights=cross * (35.*mu2**2. - 30.*mu2 + 3.)/8.)
        result['Pxy2'] = 5. * Pxy2_unnorm / counts * V_cell
        result['Pxy4'] = 9. * Pxy4_unnorm / counts * V_cell

    return result

powerspectrum.jit = jax.jit(powerspectrum, static_argnames=('sharding','mas_order','multipole_axis'))
crosspowerspectrum.jit = jax.jit(crosspowerspectrum, static_argnames=('sharding', 'mas_order', 'multipole_axis'))
