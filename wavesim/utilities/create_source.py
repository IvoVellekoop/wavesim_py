import numpy as np
from typing import Sequence
from scipy.signal.windows import gaussian

from wavesim.engine import SparseArray
from wavesim.engine.index_utils import shape_like

def point_source(amplitude: complex = 1.0) -> np.ndarray:
    return np.full(shape=(1, 1, 1), fill_value=amplitude, dtype=np.complex64)


def plane_wave(shape: shape_like, 
    amplitude: complex = 1.0, 
    theta: float = None, 
    phi: float = None, 
    wavelength: float = None, 
    pixel_size: float = None
) -> np.ndarray:
    """Define a plane wave source. The source can be given an incident angle theta

    Args:
        shape: shape of the source (3D array)
        amplitude: amplitude to scale the source by. Default is 1.0
        theta: angle of incidence of the source with respect to the source axis
        phi: angle of incidence of the source in the plane orthogonal to the source axis
        wavelength: wavelength in micrometers (um)
        pixel_size: pixel size in wavelength units
    Returns:
        data: source values (3D array of complex numbers with shape=shape)
    """
    # Check that the shape is 3D and has one or two dimensions > 1 and one dimension == 1
    if len(shape) != 3 or (shape.count(1) != 1 and shape.count(1) != 2):
        raise IndexError(f"Shape {shape} is not valid for plane wave source")

    data = np.ones(shape=shape, dtype=np.complex64)
    if theta is not None:
        data = source_angled(data, theta, wavelength, pixel_size)
    data = amplitude * data
    assert data.shape == shape, f"Data shape {data.shape} does not match expected shape {shape}"
    return data.astype(np.complex64)


def gaussian_beam(shape: shape_like, 
    amplitude: complex = 1.0, 
    alpha: float = 3, 
    sigma: float = None, 
    theta: float = None, 
    phi: float = None, 
    wavelength: float = None, 
    pixel_size: float = None
) -> np.ndarray:
    """Define a plane wave source with a Guassian intensity profile, given by 
    :math:`w(n) = e^{ -\frac{1}{2} { \left( \alpha \frac{n}{(m-1)/2} \right) }^2 } = e^{-n^2 / 2\sigma^2}`

    gaussian(m, sigma) from scipy.signal.windows gives the same output as gausswin(m, alpha) from MATLAB,
    where m is the number of points in the Gaussian window. sigma = (m - 1) / (2 * alpha)

    The Guassian beam can be given an incident angle theta

    Args:
        shape: shape of the source (3D array)
        amplitude: amplitude to scale the source by. Default is 1.0
        alpha: (optional, instead of sigma) width factor for Gaussian window. Default is 3.
        sigma: (optional, instead of alpha) standard deviation
        theta: angle of incidence of the source with respect to the source axis
        phi: angle of incidence of the source in the plane orthogonal to the source axis
        wavelength: wavelength in micrometers (um)
        pixel_size: pixel size in wavelength units
    Returns:
        data: source values (3D array of complex numbers with shape=shape)
    """

    # Check that the shape is 3D and has one or two dimensions > 1 and one dimension == 1
    if len(shape) != 3 or (shape.count(1) != 1 and shape.count(1) != 2):
        raise IndexError(f"Shape {shape} is not valid for gaussian beam source")

    axs = np.where(np.asarray(shape) != 1)[0]
    m = shape[axs[0]]  # number of points in the Gaussian window
    if sigma is None:  # alpha is given as input and sigma is computed from it
        sigma = (m - 1) / (2 * alpha)  # Standard deviation for the Gaussian beam
    data = gaussian(m, sigma)
    if theta is not None:
        data = source_angled(data, theta, wavelength, pixel_size)

    if shape.count(1) == 1:  # shape is 1 in one axes, for e.g. (1, y, z), so a 2D Gaussian beam
        data_ = gaussian(shape[axs[1]], sigma)
        if phi is not None:
            data_ = source_angled(data_, phi, wavelength, pixel_size)
        data = data[:, None] * data_  # 2D Gaussian beam
    data = np.expand_dims(amplitude * data, axis=np.where(np.asarray(shape) == 1)[0].tolist())
    assert data.shape == shape, f"Data shape {data.shape} does not match expected shape {shape}"
    return data.astype(np.complex64)


def source_angled(source, angle, wavelength, pixel_size):
    kx = 2 * np.pi / wavelength * np.sin(angle)
    x = np.arange(1, source.shape[0] + 1) * pixel_size
    return source * np.exp(1j * kx * x)
