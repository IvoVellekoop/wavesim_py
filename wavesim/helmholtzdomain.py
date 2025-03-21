import numpy as np
import numba
import cupy

from wavesim.engine import (
    dispatch,
    NumpyArray,
    Array,
    CupyArray,
    scale,
    new_like,
)
from .domain import Domain
from .engine.array import as_complex, copy, fft, ifft, multiply
from .utilities import laplace_kernel_1d


class BasicHelmholtzDomain(Domain):
    """
    Linear problem of the form :math:`\nabla^2 x + k^2(r) x = -S`.

    This basic form has no special treatment for boundaries; these are treated as periodic in all directions.

    Note: to be consistent with the Maxwell's equations,
    the wavenumber `k(r)=\omega/v(r)` is specified using a permittivity and a wavelength,
    such that `k^2(r) = \epsilon(r) \left(\frac{2\pi}{\lambda}\right)^2`,
    with `\epsilon(r)=n^2(r)` the relative permittivity and `\lambda` the wavelength.

    """

    def __init__(
        self,
        *,
        permittivity: Array,
        pixel_size: float,
        wavelength: float,
        center_radius_override: (complex, float) = None,
    ):
        """
        Args:
            permittivity: Relative permittivity (refractive index squared).
                Absorption is represented by a positive imaginary component of the permittivity.
            pixel_size:
            wavelength: Vacuum wavelength.
            center_radius_override: Override the center and radius of the enclosing circle.
                When missing (default), the center and radius are determined from the permittivity array.
        """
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
        kernels = []
        for d in range(self.ndim):
            kernel_1d = laplace_kernel_1d(self.pixel_size, permittivity.shape[d])
            kernel_1d = self.scale * np.fft.fft(kernel_1d).real
            if d == 0:
                kernel_1d = kernel_1d + self.shift
            kernels.append(new_like(permittivity, kernel_1d).transpose(0, to=d, ndim=self.ndim))
        self.kernels = tuple(kernels)

    def propagator(self, x: Array, /, *, buffers: dict | None = None, out: Array):
        """Applies the operator (L+1)^-1 x."""
        if not x.is_full:
            copy(x, out=out)
            x = out

        axes = tuple(range(self.ndim))
        fft(x, axes=axes, out=out)
        helmholtz_kernel(out, *self.kernels, out=out)
        ifft(out, axes=axes, out=out)

    def inverse_propagator(self, x: Array, /, *, out: Array):
        """Applies the operator (L+1)^-1 x."""
        if not x.is_full:
            copy(x, out=out)
            x = out

        axes = tuple(range(self.ndim))
        fft(x, axes=axes, out=out)
        inverse_helmholtz_kernel(out, *self.kernels, out=out)
        ifft(out, axes=axes, out=out)

    def medium(self, x: Array, /, *, buffers: dict = {}, out: Array):
        """Applies the operator B=1-V."""
        multiply(x, self.B_scat, out=out)


@dispatch
def helmholtz_kernel(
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
    _numba_helmholtz_kernel(x.d, kernel_x.d, kernel_y.d, kernel_z.d, out.d)


@dispatch
def helmholtz_kernel(x: CupyArray, kernel_x: CupyArray, kernel_y: CupyArray, kernel_z: CupyArray, /, *, out: CupyArray):
    """Applies the operator (L+1)^-1 x.

    Args:
        x: The input array. Must have shape (N_x, N_y, N_z).
        kernel_x: The kernel along the x-axis. Must have shape (N_x, 1, 1).
        kernel_y: The kernel along the y-axis. Must have shape (1, N_y, 1).
        kernel_z: The kernel along the z-axis. Must have shape (1, 1, N_z).
        out: The output array. Must have the same shape as x.
    """
    _cupy_helmholtz_kernel(x.d, kernel_x.d, kernel_y.d, kernel_z.d, out.d)


@dispatch
def inverse_helmholtz_kernel(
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
    _numba_inverse_helmholtz_kernel(x.d, kernel_x.d, kernel_y.d, kernel_z.d, out.d)


@dispatch
def inverse_helmholtz_kernel(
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
    _cupy_inverse_helmholtz_kernel(x.d, kernel_x.d, kernel_y.d, kernel_z.d, out.d)


#
# actual implementation of the kernels:
#
@numba.njit
def _numba_helmholtz_kernel(
    x: np.ndarray, kernel_x: np.ndarray, kernel_y: np.ndarray, kernel_z: np.ndarray, out: np.ndarray
):
    """Applies the operator (L+1)^-1 x."""
    out[:] = x / (kernel_x + kernel_y + kernel_z)


@numba.njit
def _numba_inverse_helmholtz_kernel(
    x: np.ndarray, kernel_x: np.ndarray, kernel_y: np.ndarray, kernel_z: np.ndarray, out: np.ndarray
):
    """Applies the operator (L+1) x."""
    out[:] = x * (kernel_x + kernel_y + kernel_z)


_cupy_helmholtz_kernel = cupy.ElementwiseKernel(
    "T x, T kernel_x, T kernel_y, T kernel_z",
    "T out",
    "out = x / (kernel_x + kernel_y + kernel_z)",
    "helmholtz_kernel",
)

_cupy_inverse_helmholtz_kernel = cupy.ElementwiseKernel(
    "T x, T kernel_x, T kernel_y, T kernel_z",
    "T out",
    "out = x * (kernel_x + kernel_y + kernel_z)",
    "inverse_helmholtz_kernel",
)
