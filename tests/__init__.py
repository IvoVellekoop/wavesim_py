from typing import Union

import numpy as np
from wavesim.domain import Domain

from wavesim.array import array_like, Array, shape_type
from wavesim.numpyarray import NumpyArray
from wavesim.functions import subtract
from wavesim.iteration import forward, preconditioned_operator, preconditioner, preconditioned_iteration

all = np.all


def random_vector(shape: shape_type) -> Array:
    """Construct a random vector for testing operators"""
    scale = np.sqrt(0.5)
    return NumpyArray(
        np.random.normal(loc=0, scale=scale, size=shape) + 1.0j * np.random.normal(loc=0, scale=scale, size=shape)
    )


def random_permittivity(shape: shape_type) -> Array:
    """Construct a random permittivity (n^2) between 1 and 4 with a small positive imaginary part"""
    return NumpyArray(
        np.random.uniform(low=1.0, high=4.0, size=shape) + 1.0j * np.random.uniform(low=0.0, high=0.4, size=shape)
    )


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


def domain_operator(domain: Domain, function: str, **kwargs):
    """Constructs various operators by combining calls to 'medium', 'propagator', etc.

    todo: this is currently very inefficient because of the overhead of copying data to and from the device
    """

    def potential_(dom, x, *, out):
        dom.medium(x, out=out)
        subtract(x, out, out=out)

    fn = {
        "medium": domain.medium,
        "propagator": domain.propagator,
        "inverse_propagator": domain.inverse_propagator,
        "potential": potential_,
        "forward": lambda x, out: forward(domain, x, out=out),
        "preconditioned_operator": lambda x, out: preconditioned_operator(domain, x, out=out),
        "preconditioner": lambda x, out: preconditioner(domain, x, out=out),
        "richardson": lambda x, out: preconditioned_iteration(domain, x, out=out, tmp=out, **kwargs),
    }[function]

    def operator_(x):
        if np.isscalar(x):
            a = domain.allocate(x)
        else:
            a = x.copy()  # since some operators overwrite the input, we need to make a copy
        out = domain.allocate()
        fn(a, out=out)
        return out

    return operator_


def full_matrix(operator):
    """Converts operator to a 2D square matrix of size np.prod(d) x np.prod(d)

    :param operator: Operator to convert to a matrix. This function must be able to accept a 0 scalar, and
                     return a vector of the size and data type of the domain.
    """
    # apply the operator to 0 so that we can get size and data type
    test = operator(0.0)
    shape = test.shape
    nf = np.prod(shape)

    # construct matrix and source
    M = np.zeros((nf, nf), dtype=test.dtype)
    b_data = np.zeros(shape, dtype=test.dtype)
    b = NumpyArray(b_data, dtype=test.dtype, copy=False)
    for i in range(nf):
        b_data.ravel()[i] = 1
        M[:, i] = operator(b).gather().ravel()
        b_data.ravel()[i] = 0

    return M
