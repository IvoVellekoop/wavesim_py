import numpy as np
import matplotlib.pyplot as plt
from tests import relative_error
from scipy.signal.windows import gaussian
from scipy.fft import fftn, ifftn, fftshift
from PIL.Image import BILINEAR, fromarray, open

from wavesim.engine.index_utils import shape_like
from wavesim.engine import Array, CupyArray, NumpyArray, SparseArray
from wavesim.utilities import normalize


def random_permittivity(shape: shape_like, factory=NumpyArray) -> Array:
    np.random.seed(0)  # Set the random seed for reproducibility
    n = (1.0 + np.random.rand(*shape).astype(np.float32) +
         0.03j * np.random.rand(*shape).astype(np.float32))  # Random refractive index
    n = smooth_n(n, shape)  # Low pass filter to remove sharp edges
    n.real = normalize(n.real, a=1.0, b=2.0)  # Normalize to [1, 2]
    n.imag = normalize(n.imag, a=0.0, b=0.03)  # Normalize to [0, 0.03]
    # make sure that the imaginary part of n² is positive
    mask = (n ** 2).imag < 0
    n.imag[mask] *= -1.0

    n[0:5, :, :] = 1
    n[-5:, :, :] = 1
    return factory(n ** 2)


def smooth_n(n, shape):
    """Low pass filter to remove sharp edges"""
    n_fft = fftn(n)
    w = (window(shape[1]).T @ window(shape[0])).T[:, :, None] * window(shape[2]).reshape(1, 1, shape[2])
    n = ifftn(n_fft * fftshift(w))
    n = np.clip(n.real, a_min=1.0, a_max=None) + 1.0j * np.clip(n.imag, a_min=0.0, a_max=None)

    assert (n ** 2).imag.min() >= 0, 'Imaginary part of n² is negative'
    assert n.shape == shape, 'n and shape do not match'
    assert n.dtype == np.complex64, 'n is not complex64'
    return n


def window(x):
    """Create a window function for low pass filtering"""
    c0 = round(x / 4)
    cl = (x - c0) // 2
    cr = cl
    if c0 + cl + cr != x:
        c0 = x - cl - cr
    return np.concatenate((np.zeros((1, cl), dtype=np.complex64), 
                           np.ones((1, c0), dtype=np.complex64), 
                           np.zeros((1, cr), dtype=np.complex64)), axis=1)


def construct_source(source_type, at, shape, factory=NumpyArray):
    if source_type == 'point':
        return SparseArray.point(at=at, shape=shape)
    elif source_type == 'plane_wave':
        return source_plane_wave(at, shape, factory)
    elif source_type == 'gaussian_beam':
        return source_gaussian_beam(at, shape, factory)
    else:
        raise ValueError(f"Unknown source type: {source_type}")


def source_plane_wave(at, shape, factory=NumpyArray):
    """ Set up source, with size same as n + 2*boundary_widths, 
        and a plane wave source on one edge of the domain """
    # TODO: use CSR format instead?
    data = factory(np.ones((1, shape[1], shape[2]), dtype=np.complex64))  # the source itself
    return SparseArray(data, at=at, shape=shape, dtype=np.complex64)


def source_gaussian_beam(at, shape, factory=NumpyArray):
    """ Set up source, with size same as n + 2*boundary_widths, 
        and a Gaussian beam source on one edge of the domain """
    # TODO: use CSR format instead?
    std = (shape[1] - 1) / (2 * 3)
    data = gaussian(shape[1], std)
    data = np.outer(gaussian(shape[2], std), data)
    data = factory(data[None, ...], dtype=np.complex64)
    return SparseArray(data, at=at, shape=shape, dtype=np.complex64)
