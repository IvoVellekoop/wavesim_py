import numpy as np
import numba
import cupy

from wavesim.engine import (
    dispatch,
    NumpyArray,
    Array,
    CupyArray,
    pad,
    scale,
    new_like,
)
from .domain import Domain
from .engine.array import array_like, as_complex, copy, fft, ifft, multiply
from .utilities import laplace_kernel_1d, diff_kernel_1d


class HelmholtzDomain(Domain):
    """
    Represents a domain with wrapping correction using V_wrap.
    Child classes implement the Helmholtz or Maxwell equations.
    """

    def __init__(
        self,
        *,
        permittivity: Array,
        pixel_size: float,
        wavelength: float,
        periodic: tuple[bool, bool, bool] = (False, False, False),
        boundary_width: int = 8,  # todo: remove (legacy, not used anymore)
    ):
        super().__init__(
            pixel_size=pixel_size,
            shape=permittivity.shape,
            allocator=permittivity.factory().to_complex(),
            periodic=periodic,
            wavelength=wavelength,
        )

        # compute shift and scale for the permittivity
        if permittivity.gather().imag.min() < 0:  # todo: change to something more efficient
            raise ValueError("Permittivity cannot contain gain")

        # Determine optimum shift to reduce ||V|| and scale so that ||V|| = 0.95
        permittivity = as_complex(permittivity)
        center, radius = permittivity.enclosing_circle()
        self.scale = -0.95j / radius
        self.shift = self.scale * center + 1.0

        # Apply shift and scale. Note that the permittivity needs to be scaled with k0² to get the potential
        scale(-self.scale, permittivity, offset=self.shift, out=permittivity)  # 1-V_scat
        self.B_scat = permittivity
        self.scale = self.scale / self.k02  # we skipped multiplying the permittivity by k0²

        # Construct the propagator kernels
        self.kernels = np.empty(self.ndim, dtype=object)
        for d in range(self.ndim):
            kernel_1d = diff_kernel_1d(self.pixel_size, permittivity.shape[d])
            # kernel_1d = -1.0j * np.sqrt(np.abs(self.scale)) * np.fft.fft(kernel_1d).imag  # should be k_x, k_y, k_z
            kernel_1d = np.sqrt(np.abs(self.scale)) * self.coordinates_f(d)

            self.kernels[d] = new_like(permittivity, kernel_1d)  # .transpose(0, to=d, ndim=self.ndim)

    def allocate(self, data: array_like | None = None, **kwargs) -> Array:
        # add boundaries to permittivity, resulting in a block array with width-1 boundaries as outer blocks
        boundary_widths = [(0, 0) if p else (1, 1) for p in self.periodic]
        main = self.allocator.__call__(data, copy=True, **kwargs)
        padded = pad(main, boundary_widths, block_array=True)

        # store edge data as attributes in main
        sides = np.empty((self.ndim, 2), dtype=object)
        for d in range(self.ndim):
            if not self.periodic[d]:
                idx = [b[0] for b in boundary_widths]  # index of 'main' in 'padded'
                idx[d] = 0
                sides[d, 0] = padded.blocks[tuple(idx)]
                idx[d] = 2
                sides[d, 1] = padded.blocks[tuple(idx)]

        main.sides = sides
        return main

    def propagator(self, x: Array, /, *, out: Array):
        """Applies the operator (L+1)^-1 x."""
        if (self.kernels[0].shape, self.kernels[1].shape, self.kernels[2].shape) != (
            (x.shape[0], 1, 1),
            (1, x.shape[1], 1),
            (1, 1, x.shape[2]),
        ):
            raise ValueError("Kernel sizes do not match the input array size")

        if not x.is_full:
            copy(x, out=out)
            x = out

        axes = tuple(range(self.ndim))
        fft(x, axes=axes, out=out)
        helmholtz_kernel2(out, *tuple(self.kernels), self.shift, out=out)
        ifft(out, axes=axes, out=out)

    def inverse_propagator(self, x: Array, /, *, out: Array):
        """Applies the operator (L+1)^-1 x."""
        if (self.kernels[0].shape, self.kernels[1].shape, self.kernels[2].shape) != (
            (x.shape[0], 1, 1),
            (1, x.shape[1], 1),
            (1, 1, x.shape[2]),
        ):
            raise ValueError("Kernel sizes do not match the input array size")

        if not x.is_full:
            copy(x, out=out)
            x = out

        axes = tuple(range(self.ndim))
        fft(x, axes=axes, out=out)
        inverse_helmholtz_kernel2(out, *tuple(self.kernels), self.shift, out=out)
        ifft(out, axes=axes, out=out)

    def medium(self, x: Array, /, *, buffers: dict, out: Array):
        """Applies the operator B=1-V."""
        multiply(x, self.B_scat, out=out)


@dispatch
def helmholtz_kernel2(
    x: NumpyArray, k_x: NumpyArray, k_y: NumpyArray, k_z: NumpyArray, shift: complex, /, *, out: NumpyArray
):
    """Applies the operator (L+1)^-1 x.

    Args:
        x: The input array. Must have shape (N_x, N_y, N_z).
        k_x: The kernel along the x-axis. Must have shape (N_x, 1, 1).
        k_y: The kernel along the y-axis. Must have shape (1, N_y, 1).
        k_z: The kernel along the z-axis. Must have shape (1, 1, N_z).
        shift: The offset, including scaled -1.0j*V0 and 1.0.
        out: The output array. Must have the same shape as x.
    """
    _numba_helmholtz_kernel(x.d, k_x.d, k_y.d, k_z.d, shift, out.d)


@dispatch
def helmholtz_kernel2(
    x: CupyArray, k_x: CupyArray, k_y: CupyArray, k_z: CupyArray, shift: complex, /, *, out: CupyArray
):
    _cupy_helmholtz_kernel(x.d, k_x.d, k_y.d, k_z.d, shift, out.d)


@dispatch
def inverse_helmholtz_kernel2(
    x: NumpyArray, k_x: NumpyArray, k_y: NumpyArray, k_z: NumpyArray, shift: complex, /, *, out: NumpyArray
):
    """Applies the operator (L+1)^-1 x.

    Args:
        x: The input array. Must have shape (N_x, N_y, N_z).
        k_x: The kernel along the x-axis. Must have shape (N_x, 1, 1).
        k_y: The kernel along the y-axis. Must have shape (1, N_y, 1).
        k_z: The kernel along the z-axis. Must have shape (1, 1, N_z).
        shift: The offset, including scaled -1.0j*V0 and 1.0.
        out: The output array. Must have the same shape as x.
    """
    _numba_inverse_helmholtz_kernel(x.d, k_x.d, k_y.d, k_z.d, shift, out.d)


@dispatch
def inverse_helmholtz_kernel2(
    x: CupyArray, k_x: CupyArray, k_y: CupyArray, k_z: CupyArray, shift: complex, /, *, out: CupyArray
):
    _cupy_inverse_helmholtz_kernel(x.d, k_x.d, k_y.d, k_z.d, shift, out.d)


@numba.njit
def _numba_helmholtz_kernel(
    x: np.ndarray, k_x: np.ndarray, k_y: np.ndarray, k_z: np.ndarray, shift: complex, out: np.ndarray
):
    """Applies the operator (L+1)^-1 x."""
    out[:] = x / (shift + 1.0j * (k_x * k_x + k_y * k_y + k_z * k_z))


@numba.njit
def _numba_inverse_helmholtz_kernel(
    x: np.ndarray, k_x: np.ndarray, k_y: np.ndarray, k_z: np.ndarray, shift: complex, out: np.ndarray
):
    """Applies the operator (L+1)^-1 x."""
    out[:] = x * (shift + 1.0j * (k_x * k_x + k_y * k_y + k_z * k_z))


_cupy_helmholtz_kernel = cupy.ElementwiseKernel(
    "T x, T k_x, T k_y, T k_z, T shift",
    "T out",
    "out = x / (shift + 1.0j * (k_x * k_x + k_y * k_y + k_z * k_z))",
    "helmholtz_kernel",
)

_cupy_inverse_helmholtz_kernel = cupy.ElementwiseKernel(
    "T x, T k_x, T k_y, T k_z, T shift",
    "T out",
    "out = x * (shift + 1.0j * (k_x * k_x + k_y * k_y + k_z * k_z))",
    "helmholtz_kernel",
)
