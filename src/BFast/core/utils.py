import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec, NamedSharding, Mesh

from .sharded_fft import irfftn_unjitted, rfftn_unjitted


def get_kmesh(dim, res):
    kx = jnp.fft.fftfreq(res, 1/res)
    kz = jnp.fft.rfftfreq(res, 1/res)
    k_tuple = get_fourier_tuple(dim, kx, kz)
    kmesh = jnp.array(jnp.meshgrid(*k_tuple, indexing='ij'))
    return kmesh

def get_kmag(dim, res):
    kmesh = get_kmesh(dim, res)
    kmag = jnp.sqrt((kmesh**2).sum(0))
    return kmag

def get_sharding():
    device_mesh = Mesh(jax.devices(), axis_names=('gpus',))
    sharding = NamedSharding(device_mesh, PartitionSpec(None, 'gpus'))
    return sharding

def shard_3D_array(array):
    device_mesh = Mesh(jax.devices(), axis_names=('gpus',))
    sharding = NamedSharding(device_mesh, PartitionSpec(None, 'gpus'))
    return jax.device_put(array, sharding)

def get_ffts(dim, sharding=None):
    if sharding is not None and dim==3:
        jitted_rfftn = jax.jit(
            rfftn_unjitted,
            # donate_argnums=0,  # doesn't help
            # in_shardings=sharding,
            out_shardings=sharding
        )
        jitted_irfftn = jax.jit(
            irfftn_unjitted,
            # donate_argnums=0,  # doesn't help
            # in_shardings=sharding,
            out_shardings=sharding
        )
        rfftn = jitted_rfftn
        irfftn = jitted_irfftn
    else:
        fft_axes = tuple(range(-dim,0))
        rfftn = lambda x: jnp.fft.rfftn(x, axes=fft_axes)
        irfftn = lambda x: jnp.fft.irfftn(x, axes=fft_axes)
    return rfftn, irfftn

def get_fourier_tuple(dim, x,z):
    fourier_tuple = list((x,)*(dim-1))
    fourier_tuple.append(z)
    fourier_tuple = tuple(fourier_tuple)
    return fourier_tuple

def get_mas_kernel(mas_order, dim, res):
    kmesh = get_kmesh(dim, res)
    return (jnp.sinc(kmesh/res)**(-mas_order)).prod(0)

def bin_field(field_k, kmag, bin_low, bin_high, irfftn):
    return irfftn((kmag >= bin_low) * (kmag < bin_high)*field_k)

def get_mu2(dim, res, los_axis):
    '''
    Compute mu^2 = (k_los / |k|)^2 on the Fourier grid, where k_los is the component
    of the wavevector along the line-of-sight axis `los_axis`. This is the cosine-squared
    of the angle between each wavevector and the (global, plane-parallel) line of sight.
    The zero mode (|k| = 0) is set to zero to avoid division by zero.
    '''
    kmesh = get_kmesh(dim, res)
    kmag = jnp.sqrt((kmesh**2).sum(0))
    k_los = kmesh[los_axis]
    mu2 = jnp.where(kmag > 0, (k_los / jnp.where(kmag > 0, kmag, 1.))**2., 0.)
    return mu2

def legendre_kernel(pole, mu2):
    '''
    Legendre polynomial L_ell(mu) evaluated as a function of mu^2, for use as a
    Fourier-space weight in the Scoccimarro (2015) redshift-space multipole estimator.
    Only even multipoles (ell = 0, 2, 4) are supported, for which L_ell depends only on mu^2.
    '''
    if pole == 0:
        return jnp.ones_like(mu2)
    elif pole == 2:
        return (3.*mu2 - 1.)/2.
    elif pole == 4:
        return (35.*mu2**2. - 30.*mu2 + 3.)/8.
    else:
        raise ValueError(f"Unsupported multipole order ell={pole}. Only ell=0,2,4 are supported.")
