from typing import Union

import numpy as np
from .array import Array
from .functions import pad, edges, boundary_spec, reshape_axis, add
from .numpyarray import NumpyArray, mix


# Preprocessing functions. These functions are used to preprocess the input parameters , i.e.,
# to add absorption and boundaries to the permittivity (refractive index²).
def add_absorbing_boundaries(permittivity: Array, boundary_widths: boundary_spec, strength: float) -> Array:
    """Pads the permittivity array with absorbing boundaries.

    Args:
        permittivity: The permittivity array
        boundary_widths: Width of the absorbing boundaries as a tuple of tuples (boundary_left, boundary_right) for each dimension, or a scalar to indicate all boundaries have the same width

    """
    if permittivity.ndim != 3:
        raise ValueError("The permittivity must be a 3-dimensional array")
    if np.isscalar(boundary_widths):
        boundary_widths = np.full((permittivity.ndim, 2), boundary_widths)

    # pad the permitivity array (repeating the values at the edges)
    # then add a linear-ramp absorption provile to each of the boundaries
    # todo: move to domain again?
    permittivity = pad(permittivity, boundary_widths, mode="edge", block_array=True)
    boundaries = edges(permittivity, boundary_widths)

    for d, (edge, w) in enumerate(zip(boundaries, boundary_widths.flat)):
        # linear ramp absorption profile
        if w == 0:
            continue
        profile = (np.arange(1, w + 1) - 0.21) / (w + 0.66)
        if d % 2 == 1:
            profile = np.flip(profile)
        mix(
            1.0, edge, 1.0j * strength, NumpyArray(reshape_axis(profile, axis=d // 2, ndim=permittivity.ndim)), out=edge
        )

    return permittivity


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
