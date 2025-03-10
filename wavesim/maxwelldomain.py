import numpy as np
import numba
import cupy

from wavesim.engine import (
    dispatch,
    NumpyArray,
    Array,
    CupyArray,
)
from .wrapcorrecteddomain import WrapCorrectedDomain

## Things to change:
# kernels should be (static?) methods
# Maxwell should create 2 kernels per axis, instead of 1
#   * modify create kernel
#       * make a method instead of function
#       * create a Bx3xBx3 matrix (operating on the 3-vector field)
#       * return the diagonal components (kernel) as well as the outer product (divergence - k terms) separately
#   * modify wrap matrix
#       * use a Bx3xBx3 matrix
#       * change norm computation (temporarily flatten into (3B)x(3B) matrix)


class MaxwellDomain(WrapCorrectedDomain):
    """
    Maxwell's equations for non-magnetic and non-birefringent materials.
    """

    def __init__(
        self,
        *,
        permittivity: Array,
        pixel_size: float,
        wavelength: float,
        periodic: tuple[bool, bool, bool] = (False, False, False),
        boundary_width: int = 8,
    ):
        # construct allocator for allocating simulation vectors,
        # which are 3-element vector fields (E-field).
        # For compatibility in the multiplication, we add a singleton dimension to the permittivity
        # Also, since we don't want any wrapping correction along the last dim (the vector elements)
        # we set periodic to True
        vector_shape = (*permittivity.shape, 3)
        permittivity = permittivity.transpose([*range(permittivity.ndim), None])  # add trailing singleton dim
        allocator = permittivity.factory().to_complex()  # construct allocator for simulation vectors
        allocator.arguments["shape"] = vector_shape  # with 3 vector elements
        periodic = (*periodic, True)  # last axis is not a spatial axis, so no wrapping correction

        super().__init__(
            shape=permittivity.shape,
            propagator_kernel=_maxwell_kernel,
            inverse_propagator_kernel=_inverse_maxwell_kernel,
            permittivity=permittivity,
            pixel_size=pixel_size,
            wavelength=wavelength,
            allocator=allocator,
            periodic=periodic,
            boundary_width=boundary_width,
        )

        # we need both the 1st order and 2nd order kernels


@dispatch
def _maxwell_kernel(
    x: NumpyArray, kernel_x: NumpyArray, kernel_y: NumpyArray, kernel_z: NumpyArray, /, *, out: NumpyArray
):
    """Applies the operator (L+1)^-1 x.

    Args:
        x: The input array. Must have shape (N_x, N_y, N_z).
        kernel_x: The kernel along the x-axis. Must have shape (N_x, 1, 1).
        kernel_y: The kernel along the y-axis. Must have shape (1, N_y, 1).
        kernel_z: The kernel along the z-axis. Must have shape (1, 1, N_z).
        out: The output array. Must have the same shape as x.
    """
    if (kernel_x.shape, kernel_y.shape, kernel_z.shape) != ((x.shape[0], 1, 1), (1, x.shape[1], 1), (1, 1, x.shape[2])):
        raise ValueError("Kernel sizes do not match the input array size")
    _numba_maxwell_kernel(x.d, kernel_x.d, kernel_y.d, kernel_z.d, out.d)


@dispatch
def _maxwell_kernel(x: CupyArray, kernel_x: CupyArray, kernel_y: CupyArray, kernel_z: CupyArray, /, *, out: CupyArray):
    """Applies the operator (L+1)^-1 x.

    Args:
        x: The input array. Must have shape (N_x, N_y, N_z).
        kernel_x: The kernel along the x-axis. Must have shape (N_x, 1, 1).
        kernel_y: The kernel along the y-axis. Must have shape (1, N_y, 1).
        kernel_z: The kernel along the z-axis. Must have shape (1, 1, N_z).
        out: The output array. Must have the same shape as x.
    """
    if (kernel_x.shape, kernel_y.shape, kernel_z.shape) != ((x.shape[0], 1, 1), (1, x.shape[1], 1), (1, 1, x.shape[2])):
        raise ValueError("Kernel sizes do not match the input array size")
    _cupy_maxwell_kernel(x.d, kernel_x.d, kernel_y.d, kernel_z.d, out.d)


@dispatch
def _inverse_maxwell_kernel(
    x: NumpyArray, kernel_x: NumpyArray, kernel_y: NumpyArray, kernel_z: NumpyArray, /, *, out: NumpyArray
):
    """Applies the operator (L+1) x.

    Args:
        x: The input array. Must have shape (N_x, N_y, N_z).
        kernel_x: The kernel along the x-axis. Must have shape (N_x, 1, 1).
        kernel_y: The kernel along the y-axis. Must have shape (1, N_y, 1).
        kernel_z: The kernel along the z-axis. Must have shape (1, 1, N_z).
        out: The output array. Must have the same shape as x.
    """
    if (kernel_x.shape, kernel_y.shape, kernel_z.shape) != ((x.shape[0], 1, 1), (1, x.shape[1], 1), (1, 1, x.shape[2])):
        raise ValueError("Kernel sizes do not match the input array size")
    _numba_inverse_maxwell_kernel(x.d, kernel_x.d, kernel_y.d, kernel_z.d, out.d)


@dispatch
def _inverse_maxwell_kernel(
    x: CupyArray, kernel_x: CupyArray, kernel_y: CupyArray, kernel_z: CupyArray, /, *, out: CupyArray
):
    """Applies the operator (L+1) x.

    Args:
        x: The input array. Must have shape (N_x, N_y, N_z).
        kernel_x: The kernel along the x-axis. Must have shape (N_x, 1, 1).
        kernel_y: The kernel along the y-axis. Must have shape (1, N_y, 1).
        kernel_z: The kernel along the z-axis. Must have shape (1, 1, N_z).
        out: The output array. Must have the same shape as x.
    """
    if (kernel_x.shape, kernel_y.shape, kernel_z.shape) != ((x.shape[0], 1, 1), (1, x.shape[1], 1), (1, 1, x.shape[2])):
        raise ValueError("Kernel sizes do not match the input array size")
    _cupy_inverse_maxwell_kernel(x.d, kernel_x.d, kernel_y.d, kernel_z.d, out.d)


@numba.njit
def _numba_maxwell_kernel(
    x: np.ndarray,
    kernel_x: np.ndarray,
    kernel_y: np.ndarray,
    kernel_z: np.ndarray,
    k_x: np.ndarray,
    k_y: np.ndarray,
    k_z: np.ndarray,
    inv_offset: np.ndarray,
    out: np.ndarray,
):
    """Applies the operator (L+1)^-1 x, which is the dyadic Green's function for vector field propagation
    with the damping term included.

    In this case, (L+1) u = -∇ × ∇ × u + offset = -∇² u + ∇ (∇ ⋅ u) + offset·u
    In Fourier space, this is L u = |k|² u - k (k ⋅ u) + offset·u
    = kernel u - k (k·u) = x
    with kernel = kernel_x + kernel_y + kernel_z

    Invert 3×3 matrix locally for each k.
    We start with the solution 1/kernel and
    use the Sherman-Morrison formula to compute the correction for the k k· term:

    u = x / kernel + k (k·x) / kernel^2 / (|k|^2/kernel + 1)
      = x / kernel + k (k·x) / kernel / (|k|^2 + kernel)
      = x / kernel + k (k·x) / kernel / offset
      = (1.0 / kernel) * (x + k (k·x) offset⁻¹)
    """
    g0_k = 1.0 / (kernel_x + kernel_y + kernel_z)
    divergence = inv_offset * (k_x * x[..., 0] + k_y * x[..., 1] + k_z * x[..., 2])
    out[..., 0] = g0_k * (x[..., 0] + k_x * divergence)
    out[..., 1] = g0_k * (x[..., 1] + k_y * divergence)
    out[..., 2] = g0_k * (x[..., 2] + k_z * divergence)


@numba.njit
def _numba_inverse_maxwell_kernel(
    x: np.ndarray,
    kernel_x: np.ndarray,
    kernel_y: np.ndarray,
    kernel_z: np.ndarray,
    k_x: np.ndarray,
    k_y: np.ndarray,
    k_z: np.ndarray,
    out: np.ndarray,
):
    """Applies the operator (L+1) x, which is the dyadic Green's function for vector field propagation
    with the damping term included.

    In this case, (L+1) u = -∇ × ∇ × x + offset = -∇² x + ∇ (∇ ⋅ x) + offset·x
    In Fourier space, this is L u = |k|² x - k (k ⋅ x) + offset·x
    = kernel u - k (k·u) = x
    """
    kernel = kernel_x + kernel_y + kernel_z
    divergence = k_x * x[..., 0] + k_y * x[..., 1] + k_z * x[..., 2]
    out[..., 0] = kernel * (x[..., 0] - k_x * divergence)
    out[..., 1] = kernel * (x[..., 1] - k_y * divergence)
    out[..., 2] = kernel * (x[..., 2] - k_z * divergence)


_cupy_maxwell_kernel = cupy.ElementwiseKernel(
    "T x, T kernel_x, T kernel_y, T kernel_z, T k_x, T k_y, T k_z, T inv_offset",
    "T out",
    """
    g0_k = 1.0 / (kernel_x + kernel_y + kernel_z)
    divergence = inv_offset * (k_x * x[..., 0] + k_y * x[..., 1] + k_z * x[..., 2])
    out[..., 0] = g0_k * (x[..., 0] + k_x * divergence)
    out[..., 1] = g0_k * (x[..., 1] + k_y * divergence)
    out[..., 2] = g0_k * (x[..., 2] + k_z * divergence)
    """,
    "maxwell_kernel",
)

_cupy_inverse_maxwell_kernel = cupy.ElementwiseKernel(
    "T x, T kernel_x, T kernel_y, T kernel_z, T k_x, T k_y, T k_z",
    "T out",
    """
    kernel = kernel_x + kernel_y + kernel_z
    divergence = k_x * x[..., 0] + k_y * x[..., 1] + k_z * x[..., 2]
    out[..., 0] = kernel * (x[..., 0] - k_x * divergence)
    out[..., 1] = kernel * (x[..., 1] - k_y * divergence)
    out[..., 2] = kernel * (x[..., 2] - k_z * divergence)
    """,
    "inverse_maxwell_kernel",
)
