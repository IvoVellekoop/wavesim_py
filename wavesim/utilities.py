import numpy as np
from .array import shape_type, Array
from .multiarray import BlockArray
from .numpyarray import NumpyArray
from .functions import split, pad


# Preprocessing functions. These functions are used to preprocess the input parameters , i.e.,
# to add absorption and boundaries to the permittivity (refractive index²).
def add_absorbing_boundaries(permittivity: Array, boundary_widths: shape_type):
    """Preprocess the input parameters for the simulation.
    Add absorption and boundaries to the permittivity (refractive index²),
    and return the preprocessed permittivity and boundaries in the format (ax0, ax1, ax2).

    :param permittivity: Refractive index². This is modified in place to add the absorbing boundaries
    :param boundary_widths: Boundary widths (in pixels). Must be a tuple with a value for each dimension.
    """
    if permittivity.ndim != 3:
        raise ValueError("The permittivity must be a 3-dimensional array")
    if np.isscalar(boundary_widths):
        boundary_widths = (boundary_widths,) * permittivity.ndim

    permittivity = pad(permittivity, boundary_widths, mode="edge", blockarray=True)
    edges = edges(permittivity, boundary_widths)

    # for each axis, construct a linear ramp boundary layer
    w = np.ones_like(m)  # Weighting function (1 everywhere)
    w = pad_boundaries(w, boundary_widths, mode="linear_ramp")  # pad w using linear_ramp
    a = 1 - w  # for absorption, inverse weighting 1 - w
    for i in range(n_dims):
        left_boundary = boundary_(boundary_widths[i])  # boundary_ is a linear window function
        right_boundary = np.flip(left_boundary)  # flip is a vertical flip
        full_filter = np.concatenate((left_boundary, np.ones(n_roi[i], dtype=np.float32), right_boundary))
        a = np.moveaxis(a, i, -1) * full_filter  # transpose to last dimension, apply filter
        a = np.moveaxis(a, -1, i)  # transpose back to original position
    a = 1j * a  # absorption is imaginary

    m = pad_boundaries(m, boundary_widths, mode="edge")  # pad m using edge values
    m = w * m + a  # add absorption to m
    return m


def boundary_(x):
    """Anti-reflection boundary layer (ARL). Linear window function

    :param x: Size of the ARL
    """
    return ((np.arange(1, x + 1) - 0.21).T / (x + 0.66)).astype(np.float32)


def pad_boundaries(x: np.ndarray, boundary_widths: shape_type, boundary_post=None, mode="constant") -> np.ndarray:
    """Pad 'x' with boundaries in all dimensions using numpy pad
    If boundary_post is specified separately, pad with boundary_widths (before) and boundary_post (after).

    :param x: Input array
    :param boundary_widths: Boundary widths for padding before and after (or just before if boundary_post not None)
    :param boundary_post: Boundary widths for padding after
    :param mode: Padding mode
    :return: Padded array
    """
    x = check_input_dims(x)  # Ensure x is a 3-d array

    if boundary_post is None:
        boundary_post = boundary_widths

    pad_width = tuple(zip(boundary_widths, boundary_post))  # pairs ((a0, b0), (a1, b1), (a2, b2))
    return np.pad(x, pad_width, mode)


def normalize(x, min_val=None, max_val=None, a=0, b=1):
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
