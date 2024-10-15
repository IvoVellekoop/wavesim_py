from typing import Union

import numpy as np

from wavesim.engine import array_like, Array, shape_type


def random_vector(shape: shape_type) -> np.ndarray:
    """Construct a random vector for testing operators"""
    scale = np.sqrt(0.5)
    return np.random.normal(loc=0, scale=scale, size=shape) + 1.0j * np.random.normal(loc=0, scale=scale, size=shape)


def random_permittivity(shape: shape_type):
    """Construct a random permittivity (n^2) between 1 and 4 with a small positive imaginary part"""
    return np.random.uniform(low=1.0, high=4.0, size=shape) + 1.0j * np.random.uniform(low=0.0, high=0.4, size=shape)


def allclose(a: Union[Array, array_like], b: Union[Array, array_like], rtol=0.0, atol=0.0, ulptol=100):
    """Check if two tensors are close to each other.

    Condition: |a-b| <= atol + rtol * maximum(|b|,|a|) + ulptol * ulp
    Where ulp is the size of the smallest representable difference between two numbers of magnitude ~max(|b[...]|)
    """
    a = a.gather() if isinstance(a, Array) else np.asarray(a)
    b = b.gather() if isinstance(b, Array) else np.asarray(b)

    # compute the size of a single ULP
    ab_max = np.maximum(np.abs(a), np.abs(b))  # max |a|, |b| for each element
    exponent = np.ceil(np.log2(ab_max.max()))
    ulp = np.maximum(_eps(a), _eps(b)) * 2**exponent
    tolerance = atol + rtol * ab_max + ulptol * ulp  # tolerance per element
    diff = np.abs(a - b)
    if np.any(diff > tolerance):
        abs_err = diff.max().item()
        rel_err = (diff / ab_max).max()
        print(f"\nabsolute error {abs_err} = {abs_err / ulp} ulp\nrelative error {rel_err}")
        return False
    else:
        return True


def _eps(a: np.ndarray) -> float:
    """Returns the epsilon (machine precision error) for the data type of a"""
    try:
        return float(np.finfo(a.dtype).eps)
    except ValueError:
        return 0.0
