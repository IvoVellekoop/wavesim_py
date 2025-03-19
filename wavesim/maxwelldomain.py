import numpy as np
import numba
import cupy

from wavesim.engine import (
    dispatch,
    NumpyArray,
    Array,
    CupyArray,
    as_complex,
    scale,
    new_like,
)
from .domain import Domain
from .utilities import laplace_kernel_1d, diff_kernel_1d


class BasicMaxwellDomain(Domain):
    """
    Time-harmonic Maxwell's equations for non-magnetic and non-birefringent materials.

    This solves systems of the form :math:`\nabla \times \nabla \times E + k^2(r) E = -S`

    This basic form has no special treatment for boundaries; these are treated as periodic in all directions.
    """

    def __init__(
        self,
        *,
        permittivity: Array,
        pixel_size: float,
        wavelength: float,
        center_radius_override: (complex, float) = None,
    ):
        """ """

        # construct allocator for simulation vectors
        # with 3 vector elements
        vector_shape = (*permittivity.shape, 3)
        allocator = permittivity.factory().to_complex()
        allocator.arguments["shape"] = vector_shape
        super().__init__(
            pixel_size=pixel_size,
            shape=permittivity.shape,
            allocator=permittivity.factory().to_complex(),
            periodic=(True, True, True),
            wavelength=wavelength,
        )

        # Determine optimum shift to reduce ||V|| and scale so that ||V|| = 0.95
        permittivity = as_complex(permittivity)
        if center_radius_override is None:
            center, radius = permittivity.enclosing_circle(enforce_gain_free=True)
        else:
            center, radius = center_radius_override
        self.scale = -0.95j / radius
        self.shift = self.scale * center + 1.0

        # Apply shift and scale. Note that the permittivity needs to be scaled with k0² to get the potential
        scale(-self.scale, permittivity, offset=self.shift, out=permittivity)  # 1-V_scat
        self.B_scat = permittivity
        self.scale = self.scale / self.k02  # we skipped multiplying the permittivity by k0²

        # Construct the propagator kernels
        self.laplace_kernels = np.empty(self.ndim, dtype=object)
        self.diff_kernels = np.empty(self.ndim, dtype=object)
        for d in range(self.ndim):
            laplace_kernel = laplace_kernel_1d(self.pixel_size, self.shape[d])
            laplace_kernel = self.scale * np.fft.fft(laplace_kernel).real
            if d == 0:
                laplace_kernel = laplace_kernel + self.shift
            diff_kernel = diff_kernel_1d(self.pixel_size, self.shape[d])
            diff_kernel = np.sqrt(1.0j * self.scale) * np.fft.fft(diff_kernel).imag
            self.laplace_kernels[d] = new_like(permittivity, laplace_kernel).transpose(0, to=d, ndim=self.ndim)
            self.diff_kernels[d] = new_like(permittivity, diff_kernel).transpose(0, to=d, ndim=self.ndim)

    def propagator(self, x: Array, *, out: Array):
        """Applies the operator (L+1)^-1 x.

        Args:
            x: The input array. Must have shape (N_x, N_y, N_z).
            out: The output array. Must have the same shape as x.
        """
        maxwell_kernel(
            x,
            self.laplace_kernels[0],
            self.laplace_kernels[1],
            self.laplace_kernels[2],
            self.diff_kernels[0],
            self.diff_kernels[1],
            self.diff_kernels[2],
            out=out,
        )


@dispatch
def maxwell_kernel(
    x: NumpyArray,
    k2_x: NumpyArray,
    k2_y: NumpyArray,
    k2_z: NumpyArray,
    k_x: NumpyArray,
    k_y: NumpyArray,
    k_z: NumpyArray,
    /,
    *,
    out: NumpyArray,
):
    """Applies the operator (L+1)^-1 x.

    Args:
        x: The input array. Must have shape (N_x, N_y, N_z).
        k2_x: The laplace kernel along the x-axis. Must have shape (N_x, 1, 1). Includes scaling and offset
        k2_y: The laplace kernel along the y-axis. Must have shape (1, N_y, 1). Includes scaling
        k2_z: The kernel along the z-axis. Must have shape (1, 1, N_z). Includes scaling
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
    k_x: np.ndarray,
    k_y: np.ndarray,
    k_z: np.ndarray,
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
    inv_offset = 1.0  # todo: check this and factor 1.0j below!
    g0_k = 1.0j / (k_x * k_x + k_y * k_y + k_z * k_z)
    divergence = inv_offset * (k_x * x[..., 0] + k_y * x[..., 1] + k_z * x[..., 2])
    out[..., 0] = g0_k * (x[..., 0] + k_x * divergence)
    out[..., 1] = g0_k * (x[..., 1] + k_y * divergence)
    out[..., 2] = g0_k * (x[..., 2] + k_z * divergence)


@numba.njit
def _numba_inverse_maxwell_kernel(
    x: np.ndarray,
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
    kernel = 1.0j * (k_x * k_x + k_y * k_y + k_z * k_z) + 1.0  # todo: check!
    divergence = k_x * x[..., 0] + k_y * x[..., 1] + k_z * x[..., 2]
    out[..., 0] = kernel * (x[..., 0] - k_x * divergence)
    out[..., 1] = kernel * (x[..., 1] - k_y * divergence)
    out[..., 2] = kernel * (x[..., 2] - k_z * divergence)


_cupy_maxwell_kernel = cupy.ElementwiseKernel(
    "T x, T k_x, T k_y, T k_z",
    "T out",
    """
    implement!
    """,
    "maxwell_kernel",
)

_cupy_inverse_maxwell_kernel = cupy.ElementwiseKernel(
    "T x, T k_x, T k_y, T k_z",
    "T out",
    """
    implement!
    """,
    "inverse_maxwell_kernel",
)
