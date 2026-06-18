## Author: Thomas Flöss (University of Vienna), 2025
import jax
import jax.numpy as jnp
from .utils import get_kmag, get_ffts, get_fourier_tuple, get_mas_kernel, bin_field, shard_3D_array, get_mu2, legendre_kernel
from .progress import pscan
from .painting import paint

def get_triangles(bin_edges, equilateral=False, open_triangles=True):
    '''
    Generate triangle configurations for bispectrum estimation based on given k-bin edges.

    Parameters
    ----------
    bin_edges : jax.Array
        The edges of the k-bins (in units of the fundamental mode of the field, kF = 2*pi/boxsize) to use for the bispectrum estimation.
    equilateral : bool, optional
        Whether to only consider equilateral triangles. Default is False.
    open_triangles : bool, optional
        Whether to include open triangles in the bispectrum estimation. Default is True.
    '''

    ot = 1*open_triangles
    nbins = bin_edges.shape[0] - 1

    mids = 0.5 * (bin_edges[1:] + bin_edges[:-1])
    widths = 0.5 * (bin_edges[1:] - bin_edges[:-1])

    x = jnp.arange(nbins)
    i, j, l = jnp.meshgrid(x,x,x, indexing='ij')

    mask = (j <= i) * (l <= j) # keep only k_3 < k_2 < k_1
    a, b, c = mids[i], mids[j], mids[l]
    wa, wb, wc = widths[i], widths[j], widths[l]

    if equilateral:
         valid = (a==b)&(b==c) # keep only equilateral triangles
    else:
         valid = (a - ot * wa) <= ((b + ot * wb) + (c + ot * wc)) # keep only (nearly-)closed triangles
    mask = mask & valid
    triangle_centers = jnp.stack([a[mask], b[mask], c[mask]], axis=-1)
    triangle_indices = jnp.stack([i[mask], j[mask], l[mask]], axis=-1)
    return {'bin_edges' : bin_edges, 'triangle_centers' : triangle_centers, 'triangle_indices' : triangle_indices}

def bin_field_or_take_previous(i_curr, i_prev, curr_bin_index, prev_bin_index, bin_low, bin_high, field, previous_fields, kmag, irfftn):
            curr_bin = curr_bin_index[i_curr]
            prev_bin = prev_bin_index[i_prev]
            return jax.lax.cond(curr_bin == prev_bin,
                                lambda _: previous_fields[i_prev],
                                lambda _: bin_field(field, kmag, bin_low[curr_bin], bin_high[curr_bin], irfftn),
                                operand=None)

def Bk(field : jax.Array | None = None, boxsize : float | None = None, bin_edges : jax.Array | None = None, mas_order : int = 0,\
        open_triangles : bool = True, equilateral : bool = False, fast : bool = True, only_B : bool = False,\
        multipole_axis : int | None = None, effective_k : bool = False, progress : bool = False, jit : bool = True, sharded : bool = False,\
        positions : jax.Array | None = None, weights : jax.Array | None = None, res : int | None = None, interlacing : bool = False) -> dict:
    '''
    Compute the bispectrum B(k1,k2,k3) of a given density field.

    In real space (multipole_axis=None) this returns the bispectrum monopole B(k1,k2,k3).
    In redshift space (multipole_axis set to the line-of-sight axis) it additionally returns the
    quadrupole and hexadecapole using the Scoccimarro (2015) FFT estimator (arXiv:1506.02729).
    This high-level function wraps around the low-level bispectrum computation function
    and handles the triangle configuration generation, JIT compilation and sharding.
    It also computes the normalization of the bispectrum and power spectrum estimates.
    If you evaluate the bispectrum multiple times with the same triangle configuration,
    it is more efficient to precompute the triangle information using `get_triangles`
    and then pass the resulting dictionary to the low-level 'bispectrum' function directly, computing the normalization once, and reusing it for subsequent calls.

    Example usage, similar to what this high-level `Bk` function does internally:
    ```
    bin_edges = jnp.arange(1, res//3 + 1)
    B_field = Bk(field, boxsize, bin_edges, mas_order=2, open_triangles=True, fast=True, only_B=False, jit=True, sharded=False
    ```)

    Parameters
    ----------
    field : jax.Array
        The input density field. Can be 1D, 2D or 3D.
    boxsize : float
        The physical size of the box in the same units as the density field.
    bin_edges : jax.Array
        The edges of the k-bins (in units of the fundamental mode of the field, kF = 2*pi/boxsize) to use for the bispectrum estimation.
        For example jnp.arange(1, res//3 + 1, 3) for a field of size 'res' in each dimension, computes the bispectrum in bins of width 3*kF, starting from kF up to res/3*kF.
    mas_order : int, optional
        The order of the mass assignment scheme to correct for, e.g. (2, 3, 4 for CIC, TSC, PCS, respectively). Default is 0 (no mass assignment correction).
    open_triangles : bool, optional
        Whether to include open triangles in the bispectrum estimation. Default is True.
    equilateral : bool, optional
        Whether to only consider equilateral triangles. Default is False.
    fast : bool, optional
        Whether to use the fast bispectrum computation method. Default is True.
        The fast algorithm pre-bins the density field for each k-bin only once, and then re-uses these binned fields to compute the bispectrum for all triangle configurations.
        This is much more efficient when many triangle configurations are to be evaluated, but uses more memory (depending on the number of k-bins).
        The slow algorithm re-bins the density field for each triangle configuration separately, which is less memory-intensive, but slower when many triangles are to be evaluated.
    only_B : bool, optional
        Whether to only compute the bispectrum B(k1,k2,k3) and not the power spectra P(k_i) (useful for shot-noise contribution). Default is False.
    multipole_axis : int or None, optional
        If None (default), only the real-space bispectrum monopole is computed and returned as 'Bk'.
        If set to an integer line-of-sight axis (0, 1, or 2 for a 3D field), the redshift-space bispectrum
        monopole, quadrupole and hexadecapole are computed using the Scoccimarro (2015) estimator and
        returned as 'Bk' (=B0), 'Bk2' and 'Bk4'. The global plane-parallel approximation is used, with the
        line of sight taken to be the given Cartesian axis of the box. The multipoles are defined with
        respect to the orientation of the largest triangle side k1 (triangle_indices[:,0]) relative to the
        line of sight, following Scoccimarro (2015).
    effective_k : bool, optional
        If True (default False), also compute the FFT-based effective (triangle-count-weighted) wavenumbers
        of the three triangle sides for each configuration, as commonly reported in the literature. These are
        returned as 'k_eff', an array of shape (N_triangles, 3) in physical units, alongside the geometric
        bin centers 'triangle_centers'. The effective k is computed in the (one-time) normalization pass and
        reuses the same FFT-binning algorithm, so it is independent of the input field.
    progress : bool, optional
        If True (default False), display a live progress bar with a time-remaining estimate while the
        bispectrum is computed. Bars are shown for the dominant phases (the per-bin FFT binning and the
        per-triangle scan) of both the normalization and measurement passes. The bar is driven from inside
        the jit-compiled scan via a throttled host callback, so it works with jit=True. Note that the time
        spent on the first call's JIT compilation happens before the scan runs and is not reflected in the
        bar; intended for single-device (non-sharded) use.
    positions : jax.Array or None, optional
        Particle positions of shape (N, dim) in the same units as boxsize. If provided (instead of `field`),
        the density field is painted from the catalog using mass-assignment of order `mas_order` (which must
        be >= 1); `res` (grid resolution) is then required. Painting uses BFast.paint and produces an
        overdensity field that the estimator deconvolves with the same `mas_order`.
    weights : jax.Array or None, optional
        Optional per-particle weights of shape (N,) used when painting from `positions`. Default None (unit weights).
    res : int or None, optional
        Grid resolution per dimension, required when painting from `positions` (ignored when `field` is given).
    interlacing : bool, optional
        If True (default False), use interlacing (Sefusatti et al. 2016) when painting from `positions` to
        suppress aliasing: a second grid shifted by half a cell is painted and combined in Fourier space.
        Requires `positions` (a pre-gridded `field` cannot be interlaced).
    jit : bool, optional
        Whether to JIT compile the bispectrum computation using jax.jit. Default is True
    sharded : bool, optional
        Whether to shard the input field across multiple devices (only implemented/useful for 3D fields). Default is False.
        For this high-level function, sharding always uses all available devices that jax.devices(), so make sure to set up the jax environment according to your preferences before calling this function.
        Note that for sharding to truly operate in a fully distributed manner, jit must be set to True!

    Return
    ------
    dict
        A dictionary containing the triangle centers 'triangle_centers', bispectrum 'Bk' and, if only_B is False, the power spectra 'Pk'.
        If multipole_axis is set, the dictionary additionally contains the redshift-space quadrupole 'Bk2' and hexadecapole 'Bk4'.
        If effective_k is True, the dictionary additionally contains the effective wavenumbers 'k_eff' of shape (N_triangles, 3).
    '''

    if positions is not None:
        assert field is None, "Provide either `field` or `positions`, not both."
        assert res is not None, "`res` (grid resolution) is required when painting from `positions`."
        assert mas_order >= 1, "Painting from `positions` requires mas_order in 1..4 (NGP/CIC/TSC/PCS); it also sets the deconvolution order."
        paint_fn = paint.jit if jit else paint
        field = paint_fn(positions, boxsize, res, mas_order=mas_order, weights=weights, interlacing=interlacing, overdensity=True)
    else:
        assert field is not None, "Provide either `field` or `positions`."
        assert not interlacing, "interlacing=True requires `positions`; a pre-gridded `field` cannot be interlaced."
    assert boxsize is not None and bin_edges is not None, "`boxsize` and `bin_edges` are required."

    dim = len(field.shape)
    res = field.shape[0]
    #assert bin_edges[-1] <= res/3, "The maximum bin edge must be less than or equal to res/3 in order to avoid aliasing effects."
    assert mas_order >= 0, "MAS order must be non-negative."
    assert multipole_axis is None or (0 <= multipole_axis < dim), "Multipole axis must be None or an integer between 0 and dim-1."

    if sharded:
        assert dim == 3, "Sharded Bk computation is only implemented for 3D fields."
        assert jit, "For sharded Bk computation, jit must be set to True to enable a properly distributed computation."
        field = shard_3D_array(field)
    else:
        sharding = None

    B_info = get_triangles(bin_edges, open_triangles=open_triangles, equilateral=equilateral)

    if jit:
        _bispectrum = bispectrum.jit
    else:
        _bispectrum = bispectrum

    # The normalization is the number of fundamental triangles in each bin, which is the same (monopole)
    # normalization for all multipoles (Scoccimarro 2015), so it is computed once with multipole_axis=None.
    # The effective k's are pure geometry, so they are computed once in the normalization pass.
    B_norm = _bispectrum(field, boxsize, **B_info, mas_order=mas_order, fast=fast, only_B=only_B, multipole_axis=None, effective_k=effective_k, progress=progress, compute_norm=True, sharding=field.sharding)
    if progress:
        # Block on the normalization pass so its progress bars finish before the measurement bars start.
        jax.block_until_ready(B_norm)
    B_field = _bispectrum(field, boxsize, **B_info, mas_order=mas_order, fast=fast, only_B=only_B, multipole_axis=multipole_axis, effective_k=False, progress=progress, compute_norm=False, sharding=field.sharding)
    if progress:
        jax.block_until_ready(B_field)

    B_field['Bk'] /= B_norm['Bk']
    if not only_B:
        B_field['Pk'] /= B_norm['Pk']

    if multipole_axis is not None:
        B_field['Bk2'] = 5. * B_field['Bk2'] / B_norm['Bk']
        B_field['Bk4'] = 9. * B_field['Bk4'] / B_norm['Bk']

    if effective_k:
        B_field['k_eff'] = B_norm['k_eff']

    return B_field

def bispectrum(field : jax.Array, boxsize : float, bin_edges : jax.Array, triangle_centers : jax.Array, triangle_indices : jax.Array,\
        mas_order : int = 0, fast : bool = True, only_B : bool = True, multipole_axis : int | None = None,\
        effective_k : bool = False, progress : bool = False, compute_norm : bool = False, sharding : jax.sharding.NamedSharding | None = None) -> dict:
    '''
    Compute the bispectrum B(k1,k2,k3) of a given density field.
    This is the low-level bispectrum computation function.
    It is more efficient when computing the bispectrum for a fixed set of triangle configurations multiple times, where the normalization can be computed once and reused.
    This function can be used directly if the triangle configurations have already been generated using `get_triangles`.
    For the high-level function that handles triangle configuration generation, JIT compilation and sharding, see `Bk`.

    Example usage, similar to what the high-level `Bk` function does internally:
    ```
    bin_edges = jnp.arange(1, res//3 + 1)
    B_info = get_triangles(bin_edges, open_triangles=True)

    if sharded:
        field = shard_3D_array(field)
        sharding = field.sharding
    else:
        sharding = None

    B_norm = bispectrum.jit(field, boxsize, **B_info, mas_order=2, compute_norm=True, sharding=sharding)
    B_field = bispectrum.jit(field, boxsize, **B_info, mas_order=2, compute_norm=False, sharding=sharding)
    B_field['Bk'] /= B_norm['Bk']
    ```

    Parameters
    ----------
    field : jax.Array
        The input density field. Can be 1D, 2D or 3D
    boxsize : float
        The physical size of the box in the same units as the density field.
    bin_edges : jax.Array
        The edges of the k-bins (in units of the fundamental mode of the field, kF = 2*pi/boxsize) to use for the bispectrum estimation.
        For example jnp.arange(1, res//3 + 1, 3) for a field of size 'res' in each dimension, computes the bispectrum in bins of width 3*kF, starting from kF up to res/3*kF.
    triangle_centers : jax.Array
        The centers of the triangle configurations to use for the bispectrum estimation. Computed using `get_triangles`.
    triangle_indices : jax.Array
        The indices of the triangle configurations to use for the bispectrum estimation. Computed using `get_triangles`.
    mas_order : int, optional
        The order of the mass assignment scheme to correct for, e.g. (2, 3, 4 for CIC, TSC, PCS, respectively). Default is 0 (no mass assignment correction).
    fast : bool, optional
        Whether to use the fast bispectrum computation method. Default is True.
        The fast algorithm pre-bins the density field for each k-bin only once, and then re-uses these binned fields to compute the bispectrum for all triangle configurations.
        This is much more efficient when many triangle configurations are to be evaluated, but uses more memory (depending on the number of k-bins).
        The slow algorithm re-bins the density field for each triangle configuration separately, which is less memory-intensive, but slower when many triangles are to be evaluated.
    only_B : bool, optional
        Whether to only compute the bispectrum B(k1,k2,k3) and not the power spectra P(k_i) (useful for shot-noise contribution). Default is True.
    multipole_axis : int or None, optional
        If None (default), only the real-space bispectrum monopole is computed (returned as 'Bk').
        If set to a line-of-sight axis (0, 1, or 2), the redshift-space bispectrum monopole, quadrupole and
        hexadecapole are computed using the Scoccimarro (2015) estimator (arXiv:1506.02729), returned as
        unnormalized 'Bk', 'Bk2', 'Bk4'. The Legendre weight L_ell(mu) is applied in Fourier space to the
        first (largest) triangle side k1, with mu = k1_los/|k1| in the global plane-parallel approximation.
        Multipoles are not computed when compute_norm is True (all multipoles share the monopole normalization).
    effective_k : bool, optional
        If True (default False) and compute_norm is True, also compute the FFT-based effective (triangle-count-weighted)
        wavenumbers of the three triangle sides, returned as 'k_eff' of shape (N_triangles, 3) in physical units.
        For each triangle bin (i,j,l), the effective k of a side is Sum_x I^|k|(x) I^0(x) I^0(x) / N_tri * kF, where
        I^0 = irfftn(bin mask) is the indicator field, I^|k| = irfftn(|q| * bin mask) is the kmag-weighted field, and
        N_tri = Sum_x I^0_i I^0_j I^0_l is the triangle count. This is geometry only and so is computed in the
        normalization pass (compute_norm=True).
    progress : bool, optional
        If True (default False), display a live progress bar with a time-remaining estimate for the per-bin
        binning scan and the per-triangle scan, driven from inside the (jit-compiled) scan via a throttled
        host callback. See the high-level `Bk` for details and caveats.
    compute_norm : bool, optional
        Whether to compute the normalization of the bispectrum and power spectrum estimates. Default is False.
    sharding : jax.sharding.NamedSharding | None, optional
        The sharding to use for the input field. Default is None (no sharding).
        Contrary to the high-level 'Bk' function, here you have to set up the sharding yourself if desired (e.g. by sharding the input field using `shard_3D_array`).
        If you want to provide your own sharding, note that the sharded FFTs require the sharding to be along the second ('y') axis.
        Note that for sharding to truly operate in a fully distributed manner, the input field must be sharded and the function must be JIT-compiled using jax.jit!

    Return
    ------
    dict
        A dictionary containing the triangle centers 'triangle_centers', bispectrum 'Bk' and, if only_B is False, the power spectra 'Pk'.
    '''

    dim = len(field.shape)
    res = field.shape[0]
    kF = 2*jnp.pi/boxsize
    V_cell = (boxsize/res)**dim
    rfftn, irfftn = get_ffts(dim, sharding)
    fourier_shape = get_fourier_tuple(dim, res, res//2+1)

    bin_edges = bin_edges[:,None,None,None]
    bin_low = bin_edges[:-1]
    bin_high = bin_edges[1:]
    nbins = bin_low.shape[0]
    ntriangles = triangle_indices.shape[0]

    kmag = get_kmag(dim, res)

    if compute_norm==True:
        field = jnp.ones(fourier_shape,  dtype=jnp.complex128 if jax.config.jax_enable_x64 else jnp.complex64)
        if sharding is not None:
            field = jax.device_put(field, sharding)

    else:
        field = rfftn(field)
        if mas_order > 0:
            field *= get_mas_kernel(mas_order, dim, res)
    
    # In the global plane-parallel approximation, the redshift-space bispectrum multipoles (Scoccimarro 2015)
    # are obtained by applying the Legendre weight L_ell(mu) in Fourier space to one (the first) triangle side,
    # where mu = k1_los/|k1|. The monopole (ell=0) reduces to the usual real-space estimator.
    # All multipoles share the same (monopole) normalization, so multipoles are skipped when compute_norm is True.
    poles = (0, 2, 4) if (multipole_axis is not None and not compute_norm) else (0,)
    if poles != (0,):
        mu2 = get_mu2(dim, res, multipole_axis)

    # Labels for the (optional) live progress bars.
    prefix = "normalization" if compute_norm else "bispectrum"
    tri_label = (lambda pole: f"{prefix}: counting triangles") if compute_norm else (lambda pole: f"{prefix}: B{pole}(k1,k2,k3)")

    if fast:
        _, fields = pscan(lambda c, i: (0., bin_field(field, kmag, bin_low[i], bin_high[i], irfftn)),
                          0., jnp.arange(nbins), nbins, f"{prefix}: binning fields",
                          progress=progress, checkpoint=False)

        if not only_B:
             _, Pk = jax.lax.scan(jax.checkpoint(lambda c, i: (0., (fields[i]**2.).sum())),
                                  init=0.,
                                  xs=jnp.arange(nbins))

        Bk = {}
        for pole in poles:
            if pole == 0:
                weighted_fields = fields
            else:
                # Pre-bin the Legendre-weighted field for each k-bin, just like the unweighted fields above.
                field_ell = field * legendre_kernel(pole, mu2)
                _, weighted_fields = pscan(lambda c, i, fl=field_ell: (0., bin_field(fl, kmag, bin_low[i], bin_high[i], irfftn)),
                                           0., jnp.arange(nbins), nbins, f"{prefix}: binning fields (l={pole})",
                                           progress=progress, checkpoint=False)
            # Side 0 (k1) carries the Legendre weight; sides 1 and 2 (k2, k3) are unweighted.
            _, Bk[pole] = pscan(lambda c, t, wf=weighted_fields: (0., (wf[t[0]] * fields[t[1]] * fields[t[2]]).sum()),
                                0., triangle_indices, ntriangles, tri_label(pole),
                                progress=progress, checkpoint=True)

    else:
        if not only_B:
            def _P(carry, i):
                return (0., (bin_field(field, kmag, bin_low[i], bin_high[i], irfftn)**2.).sum())

            _, Pk = jax.lax.scan(jax.checkpoint(_P), init=0., xs=jnp.arange(nbins))

        Bk = {}
        for pole in poles:
            # Side 0 (k1) is binned from the Legendre-weighted field; sides 1, 2 from the unweighted field.
            field_ell = field if pole == 0 else field * legendre_kernel(pole, mu2)
            def _B(binned_fields, i, field_ell=field_ell):
                curr_bin_index = triangle_indices[i]
                prev_bin_index = triangle_indices[i-1]
                # Below we check whether we can reuse previously binned fields or need to re-bin
                # The logic can be seen from the triangles from the 'get_triangles' function:
                # For k1 > k2 > k3, k1 changes least frequently, then k2, so these can often be reused from 'themselves', while, k3 changes almost all the time, but ocassionally matches k2.
                # Check whether side 0 (k1) is the same as previous side 0 (k1) -- this side carries the Legendre weight
                field1 = bin_field_or_take_previous(0, 0, curr_bin_index, prev_bin_index, bin_low, bin_high, field_ell, binned_fields, kmag, irfftn)
                # check whether side 1 (k2) is the same as previous side 1 (k2)
                field2 = bin_field_or_take_previous(1, 1, curr_bin_index, prev_bin_index, bin_low, bin_high, field, binned_fields, kmag, irfftn)
                # check whether side 2 (k3) is the same as previous side 1 (k2)
                field3 = bin_field_or_take_previous(2, 1, curr_bin_index, prev_bin_index, bin_low, bin_high, field, binned_fields, kmag, irfftn)

                return (field1, field2), (field1 * field2 * field3).sum()

            _, Bk[pole] = pscan(_B, (jnp.zeros((res,)*dim),)*2, jnp.arange(ntriangles), ntriangles,
                                tri_label(pole), progress=progress, checkpoint=True)

    if compute_norm and effective_k:
        # FFT-based effective (triangle-count-weighted) wavenumbers, as commonly reported in the literature.
        # Build the indicator field I^0_b = irfftn(bin mask) and the kmag-weighted field I^|k|_b = irfftn(|q| * bin mask)
        # for each k-bin (here 'field' is the array of ones set up in the compute_norm branch above).
        _, i0_fields = jax.lax.scan(lambda c, i: (0., bin_field(field, kmag, bin_low[i], bin_high[i], irfftn)),
                                    init=0., xs=jnp.arange(nbins))
        _, ik_fields = jax.lax.scan(lambda c, i: (0., bin_field(kmag, kmag, bin_low[i], bin_high[i], irfftn)),
                                    init=0., xs=jnp.arange(nbins))
        # For each triangle, put the |q| weight on each side (0,1,2 = k1,k2,k3) in turn; the others stay unweighted.
        _, num0 = jax.lax.scan(jax.checkpoint(lambda c, t: (0., (ik_fields[t[0]] * i0_fields[t[1]] * i0_fields[t[2]]).sum())),
                               init=0., xs=triangle_indices)
        _, num1 = jax.lax.scan(jax.checkpoint(lambda c, t: (0., (i0_fields[t[0]] * ik_fields[t[1]] * i0_fields[t[2]]).sum())),
                               init=0., xs=triangle_indices)
        _, num2 = jax.lax.scan(jax.checkpoint(lambda c, t: (0., (i0_fields[t[0]] * i0_fields[t[1]] * ik_fields[t[2]]).sum())),
                               init=0., xs=triangle_indices)
        # Normalize each numerator by the triangle count N_tri = sum_x I^0_i I^0_j I^0_l = Bk[0] (raw, unscaled).
        # The res**dim / FFT-normalization factors cancel in the ratio, leaving only the kF unit conversion.
        N_tri = Bk[0][:, None]
        k_eff = jnp.where(N_tri > 0, jnp.stack([num0, num1, num2], axis=-1) / jnp.where(N_tri > 0, N_tri, 1.), 0.) * kF

    results = {'triangle_centers' : triangle_centers * kF}
    if compute_norm:
        results['Bk'] = Bk[0] * res**dim * res**dim
        if effective_k:
            results['k_eff'] = k_eff
        if not only_B:
             results['Pk'] = Pk * res**dim
    else:
        results['Bk'] = Bk[0] * boxsize**dim * V_cell
        if not only_B:
            results['Pk'] = Pk * V_cell
        if multipole_axis is not None:
            results['Bk2'] = Bk[2] * boxsize**dim * V_cell
            results['Bk4'] = Bk[4] * boxsize**dim * V_cell

    return results

bispectrum.jit = jax.jit(bispectrum, static_argnames=('mas_order','fast','sharding','only_B','multipole_axis','effective_k','progress','compute_norm'))

