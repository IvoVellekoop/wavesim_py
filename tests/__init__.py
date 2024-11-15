from typing import Sequence
import matplotlib.pyplot as plt

import numpy as np
from scipy.special import exp1

from wavesim.engine.array import array_like, Array, subtract
from wavesim.domain import Domain
from wavesim.engine.index_utils import shape_like
from wavesim.iteration import forward, preconditioned_operator, preconditioner, preconditioned_iteration
from wavesim.engine.numpyarray import NumpyArray


def random_vector(shape: shape_like) -> Array:
    """Construct a random vector for testing operators"""
    scale = np.sqrt(0.5)
    return NumpyArray(
        (np.random.normal(scale=scale, size=shape) + 1.0j * np.random.normal(scale=scale, size=shape)).astype(
            np.complex64
        )
    )


def random_permittivity(shape: shape_like) -> Array:
    """Construct a random permittivity (n^2) between 1 and 4 with a small positive imaginary part"""
    return NumpyArray(
        (
            np.random.uniform(low=1.0, high=4.0, size=shape) + 1.0j * np.random.uniform(low=0.0, high=0.4, size=shape)
        ).astype(np.complex64)
    )


def all_close(a: Array | array_like, b: Array | array_like, rtol=0.0, atol=0.0, ulptol=100, plot=True):
    """Check if two tensors are close to each other.

    Condition: |a-b| <= atol + rtol * maximum(|b|,|a|) + ulptol * ulp
    Where ulp is the size of the smallest representable difference between two numbers of magnitude ~max(|b[...]|)
    Args:
        a: First tensor
        b: Second tensor
        rtol: Relative tolerance
        atol: Absolute tolerance
        ulptol: Tolerance in units of the smallest representable difference between two numbers
        plot: If True, plot the difference between the two arrays if it exceeds the tolerances
    """
    a = a.gather() if isinstance(a, Array) else np.asarray(a)
    b = b.gather() if isinstance(b, Array) else np.asarray(b)
    try:
        np.broadcast_shapes(a.shape, b.shape)
    except ValueError:
        print(f"Shapes do not match: {a.shape} != {b.shape}")
        return False
    if a.size == 0 and b.size == 0:
        return True

    # compute the size of a single ULP
    ab_max = np.maximum(np.abs(a), np.abs(b))  # max |a|, |b| for each element
    ulp = np.maximum(_ulp(a), _ulp(b))
    tolerance = atol + rtol * ab_max + ulptol * ulp  # tolerance per element
    diff = np.abs(a - b)
    if np.any(diff > tolerance):
        abs_err = diff.max().item()
        rel_err = (diff / ab_max).max()
        print(f"\nabsolute error {abs_err} = {abs_err / ulp} ulp\nrelative error {rel_err}")
        if plot:
            plot_difference(a, b, tolerance)
        return False
    else:
        return True


def _ulp(a: np.ndarray) -> float:
    """Returns the epsilon (machine precision error) for the data type of `a`"""
    try:
        finfo = np.finfo(a.dtype)
        exponent = np.ceil(np.log2(np.abs(a).max()))
        return float(finfo.eps) * 2.0 ** np.clip(exponent, finfo.minexp, finfo.maxexp)
    except ValueError:
        return 0.0


def plot_difference(a: np.ndarray, b: np.ndarray, tolerance: float):
    """Plot the difference between two arrays and the tolerance"""
    section = list(s // 2 for s in a.shape)
    section[0] = slice(None)
    a = a[*section]
    b = b[*section]
    tolerance = tolerance[*section]

    plt.subplot(2, 1, 1)
    plt.plot(a.real, label="a.real")
    plt.plot(b.real, label="b.real")
    plt.plot(a.imag, label="a.imag")
    plt.plot(b.imag, label="b.imag")
    plt.legend()

    plt.subplot(2, 1, 2)
    plt.plot(np.abs(a - b), label="|a-b|")
    plt.plot(np.arange(a.size), tolerance, label="tolerance")
    plt.legend()
    plt.show()


def domain_operator(domain: Domain, function: str, **kwargs):
    """Constructs various operators by combining calls to 'medium', 'propagator', etc.

    todo: this is currently very inefficient because of the overhead of copying data to and from the device
    """
    buffers = domain.allocate_buffers()

    def potential_(dom, x, *, out):
        dom.medium(x, buffers=buffers, out=out)
        subtract(x, out, out=out)

    fn = {
        "medium": lambda x, out: domain.medium(x, buffers=buffers, out=out),
        "propagator": domain.propagator,
        "inverse_propagator": domain.inverse_propagator,
        "potential": potential_,
        "forward": lambda x, out: forward(domain, x, buffers=buffers, out=out),
        "preconditioned_operator": lambda x, out: preconditioned_operator(domain, x, buffers=buffers, out=out),
        "preconditioner": lambda x, out: preconditioner(domain, x, buffers=buffers, out=out),
        "richardson": lambda x, out: preconditioned_iteration(domain, x, buffers=buffers, out=out, tmp=out, **kwargs),
    }[function]

    def operator_(x):
        a = domain.allocate(x)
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
    b = NumpyArray(b_data, dtype=test.dtype)
    for i in range(nf):
        b_data.ravel()[i] = 1
        M[:, i] = operator(b).gather().ravel()
        b_data.ravel()[i] = 0

    return M


def max_abs_error(e, e_true):
    """(Normalized) Maximum Absolute Error (MAE) ||e-e_true||_{inf} / ||e_true||

    :param e: Computed field
    :param e_true: True field
    :return: (Normalized) MAE
    """
    return np.max(np.abs(e - e_true)) / np.linalg.norm(e_true)


def max_relative_error(e, e_true):
    """Computes the maximum error, normalized by the rms of the true field

    :param e: Computed field
    :param e_true: True field
    :return: (Normalized) Maximum Relative Error
    """
    return np.max(np.abs(e - e_true)) / np.sqrt(np.mean(np.abs(e_true) ** 2))


def relative_error(e, e_true):
    """Relative error ``⟨|e-e_true|^2⟩ / ⟨|e_true|^2⟩``

    :param e: Computed field
    :param e_true: True field
    :return: Relative Error
    """
    return np.nanmean(np.abs(e - e_true) ** 2) / np.nanmean(np.abs(e_true) ** 2)


def analytical_solution(x: Sequence[float], wavelength: float):
    """Compute analytic solution for 1D propagation in a homogeneous medium with refractive index 1

    The source is a sinc function centered at x=0

    Args:
        x: 1D array of positions to compute the solution at. Must be equally spaced and increasing
        wavelength: Wavelength
    """
    x = np.abs(np.asarray(x))
    h = np.abs(x[1] - x[0])  # pixel_size
    k = 2.0 * np.pi / wavelength
    phi = k * x

    u_theory = 1.0j * h / (2 * k) * np.exp(1.0j * phi) - h / (4 * np.pi * k) * (  # propagating plane wave
        np.exp(1.0j * phi) * (exp1(1.0j * (k - np.pi / h) * x) - exp1(1.0j * (k + np.pi / h) * x))
        - np.exp(-1.0j * phi) * (-exp1(-1.0j * (k - np.pi / h) * x) + exp1(-1.0j * (k + np.pi / h) * x))
    )
    small = np.abs(k * x) < 1.0e-10  # special case for values close to 0
    u_theory[small] = 1.0j * h / (2 * k) * (1 + 2j * np.arctanh(h * k / np.pi) / np.pi)  # exact value at 0.
    return u_theory


def create_sphere(n_size, pixel_size, sphere_radius, sphere_index, bg_index, center=None):
    """
    Returns a 3-D matrix of refractive indices for single sphere and the coordinate ranges.
    The refractive index will be sphere_index inside a sphere and bg_index outside the sphere,
    with radius sphere_radius (in micrometers) and pixel_size (in micrometers).

    Args:
        n_size: Number of points in each dimension (Nx, Ny, Nz)
        pixel_size: Pixel size in micrometers
        sphere_radius: Sphere radius in micrometers
        sphere_index: Refractive index of the sphere
        bg_index: Background refractive index
        center: Center of the sphere (default: [0, 0, 0])
    """

    center = [0, 0, 0] if center is None else center

    # Calculate coordinate ranges
    center = (np.array(n_size) / 2) * pixel_size + center
    x_range = np.reshape((np.arange(1, n_size[1] + 1) * pixel_size - center[0]), (1, n_size[1], 1))
    y_range = np.reshape((np.arange(1, n_size[0] + 1) * pixel_size - center[1]), (n_size[0], 1, 1))
    z_range = np.reshape((np.arange(1, n_size[2] + 1) * pixel_size - center[2]), (1, 1, n_size[2]))

    # Calculate refractive index
    inside = (x_range**2 + y_range**2 + z_range**2) < sphere_radius**2
    n = np.ones(n_size) * bg_index + inside * (sphere_index - bg_index)

    return n, x_range, y_range, z_range
