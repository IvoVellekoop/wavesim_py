import numpy as np
from scipy.signal.windows import gaussian
from wavesim.engine.array import Array, lerp, as_complex
from wavesim.engine.functions import pad, edges, boundary_spec
from wavesim.engine.numpyarray import NumpyArray
from wavesim.engine.index_utils import shape_like

def add_absorbing_boundaries(permittivity: Array, boundary_widths: boundary_spec, strength: float) -> Array:
    """Pads the permittivity array with absorbing boundaries.

    Args:
        permittivity: The permittivity array
        strength: Strength of the absorbing boundaries.
            This is the largest imaginary part of the curve that is added to the permittivity
        boundary_widths: Width of the absorbing boundaries as an array of shape (ndim, 2) or a
            tuple of tuples (boundary_left, boundary_right), or a scalar to indicate all boundaries have the same width
    """
    ndim = permittivity.ndim
    permittivity = as_complex(permittivity)  # ensure permittivity has a complex data type
    if ndim != 3:
        raise ValueError("The permittivity must be a 3-dimensional array")
    if np.isscalar(boundary_widths):
        boundary_widths = np.full((ndim, 2), boundary_widths)
    else:
        boundary_widths = np.asarray(boundary_widths)
        if boundary_widths.shape != (ndim, 2):
            raise ValueError(
                "The number of boundary widths must match the number of dimensions of the permittivity array"
            )

    # pad the permittivity array (repeating the values at the edges)
    # then add a linear-ramp absorption profile to each of the boundaries
    permittivity = pad(permittivity, boundary_widths, mode="edge", block_array=False)
    boundaries = edges(permittivity, boundary_widths)

    for (d, side), edge in np.ndenumerate(boundaries):
        # linear ramp absorption profile
        # this interpolates between the original permittivity and 1.0j * strength
        width = boundary_widths[d, side]
        if width == 0:
            continue
        profile = (np.arange(1, width + 1) - 0.21) / (width + 0.66)  # this gives 1 - weight
        profile = NumpyArray(profile if side == 1 else np.flip(profile))
        profile = profile.transpose(0, to=d, ndim=ndim)  # align array along d axis, broadcast along other axes
        lerp(edge, 1.0j * strength, profile, out=edge)

    return permittivity


def construct_source(source_type: str, shape: shape_like) -> np.ndarray:
    """ Set up source of source_type and shape=shape.

    Args:
        source_type: type of source ('point', 'plane_wave', 'gaussian_beam')
        shape: shape of the source (3D array)
    Returns:
        data: source values (3D array of complex numbers with shape=shape)
    """

    if source_type == 'point':
        data = np.ones((1, 1, 1))
    elif source_type == 'plane_wave' or source_type == 'gaussian_beam':
        # Check that the shape is 3D and has one or two dimensions > 1 and one dimension == 1
        if len(shape) != 3 or (shape.count(1) != 1 and shape.count(1) != 2):
            raise IndexError(f"Shape {shape} is not valid for plane wave or gaussian beam source")
        if source_type == 'plane_wave':
            data = np.ones(shape)
        elif source_type == 'gaussian_beam':
            if shape.count(1) == 2:
                # 1D Gaussian beam
                axs = np.where(np.asarray(shape) != 1)[0]
                std = (shape[axs[0]] - 1) / 6
                data = gaussian(shape[axs[0]], std)
            elif shape.count(1) == 1:
                axs = np.where(np.asarray(shape)!=1)[0]
                std = (shape[axs[0]] - 1) / 6  # Standard deviation for the Gaussian beam
                data = gaussian(shape[axs[0]], std)[:, None] * gaussian(shape[axs[1]], std)  # 2D Gaussian beam
            data = np.expand_dims(data, axis=np.where(np.asarray(shape) == 1)[0].tolist())
            assert data.shape == shape, f"Data shape {data.shape} does not match expected shape {shape}"
    else:
        raise ValueError(f"Invalid source type: {source_type}. Must be one of ['point', 'plane_wave', 'gaussian_beam']")
    return data


def normalize(x: np.ndarray, 
              min_val: float = None, max_val: float = None, 
              a: float = 0, b:float = 1) -> float:
    """Normalize x to the range [a, b]

    :param x: Input array
    :param min_val: Minimum value (of x)
    :param max_val: Maximum value (of x)
    :param a: Lower bound for normalization
    :param b: Upper bound for normalization
    :return: Normalized x
    """
    if min_val is None:
        min_val = x.min()
    if max_val is None:
        max_val = x.max()
    normalized_x = (x - min_val) / (max_val - min_val) * (b - a) + a
    return normalized_x


def laplace_kernel_1d(pixel_size: float, length: int) -> np.ndarray:
    """Compute the kernel for the Laplace operator

    Returns:
        The kernel for the Laplace operator in real space.
        The elements at negative positions are wrapped to the end of the array.
    """

    # original way (introduces wrapping artifacts in the kernel)
    # return -self.coordinates_f(dim) ** 2

    # new way: uses exact Laplace kernel in real space, and returns Fourier transform of that
    x = np.fft.ifftshift(np.arange(-np.floor(length / 2), np.ceil(length / 2), dtype=np.float64)) * np.pi
    if x.size == 1:
        return x  # = [0.0]

    # x_kernel = 2.0 * c / x**2 - 2.0 * s / x**3 + s / x
    # with all s=sin(x)=0
    x[0] = 1  # prevent division by 0 warning
    x_kernel = 2.0 * np.cos(x) / x**2
    x_kernel[0] = 1.0 / 3.0  # remove singularity at x=0
    x_kernel *= -np.pi**2 / pixel_size**2
    return x_kernel
