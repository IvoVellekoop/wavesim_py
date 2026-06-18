import numpy as np
import numba
import cupy
from numpy._typing import NDArray
import logging

from wavesim.domain import Domain
from wavesim.engine import (
    NumpyArray,
    Array,
    CupyArray,
    copy,
    CupyBackend,
    NumpyBackend,
    Medium,
)
from wavesim.utilities import laplace_kernel_1d

logger = logging.getLogger(__name__)


class Helmholtz(Domain):
    """
    Helmholtz equation with an inhomogeneous refractive index.
    """

    def __init__(
        self,
        *,
        permittivity: Medium,
        wavelength: float,
    ):
        if permittivity.blocked:
            raise ValueError("Blocked media are not supported. Please use HelmholtzSplit instead.")

        super().__init__(medium=permittivity, vector_shape=permittivity.full_shape)
        self._medium.check_pixel_size(wavelength)

        self.wavelength = wavelength
        self.k02 = (2.0 * np.pi / self.wavelength) ** 2
        self.scale, self.shift = self._medium._scale(base_scale=-0.95j)
        self.scale /= self.k02  # (not included in the medium scaling, so we need to divide by it here)

        # Construct the propagator kernels, which are just the scaled k-space coordinates
        # todo: cleaner to compute _laplace kernel using the coordinates_f?
        k_scale = -(1.0j * self.scale).real
        self.kernels = tuple(
            self.backend.allocate(
                k_scale * _laplace_kernel(self.full_shape[d], self.periodic[d], self.pixel_size[d])
            ).roll_axis(d + 1, ndim=self.ndim)
            for d in range(self.ndim)
        )

        # select the proper kernels for this backend
        if isinstance(self.backend, NumpyBackend):
            kk: tuple[NumpyArray, ...] = self.kernels  # type: ignore
            self._helmholtz_kernel = lambda x, out: _numba_helmholtz_kernel(
                x.d, kk[0].d, kk[1].d, kk[2].d, self.shift, out.d
            )
            self._inverse_helmholtz_kernel = lambda x, out: _numba_inverse_helmholtz_kernel(
                x.d, kk[0].d, kk[1].d, kk[2].d, self.shift, out.d
            )
        elif isinstance(self.backend, CupyBackend):
            kk: tuple[CupyArray, ...] = self.kernels  # type: ignore
            self._helmholtz_kernel = lambda x, out: _cupy_helmholtz_kernel(
                x.d, kk[0].d, kk[1].d, kk[2].d, self.shift, out.d
            )
            self._inverse_helmholtz_kernel = lambda x, out: _cupy_inverse_helmholtz_kernel(
                x.d, kk[0].d, kk[1].d, kk[2].d, self.shift, out.d
            )
        else:
            raise ValueError(f"Unsupported backend {type(self.backend)}")

        # self.domains = np.zeros(block_shape(permittivity), dtype=object)
        # self.block_boundaries = permittivity.boundaries if isinstance(permittivity, BlockArray) else ((),) * self.ndim

        # # compute how many wrapping/transfer corrections we have
        # single_block = np.asarray(self.domains.shape) == 1  # dimensions along which there is only one subdomain
        # no_correction = [bool(s == 1 and p) for p, s in zip(self.periodic, self.domains.shape)]
        # boundary_widths = np.full((self.ndim, 2), boundary_width)
        # boundary_widths[no_correction, :] = 0

    def medium(self, x: Array, /, *, out: Array):
        self._medium.apply(x, out=out)

    def propagator(self, x: Array, /, *, out: Array):
        """Applies the operator (L+1)^-1 x."""
        if not x.is_full:
            copy(out, x)
            x = out

        axes = tuple(range(x.ndim))
        x.fft(axes=axes, out=out)
        self._helmholtz_kernel(out, out=out)
        out.ifft(axes=axes, out=out)

    def inverse_propagator(self, x: Array, /, *, out: Array):
        """Applies the operator (L+1) x .

        This operation is not needed for the Wavesim algorithm, but is provided for testing purposes,
        and can be used to evaluate the residue of the solution.
        """
        if not x.is_full:
            copy(out, x)  # todo: not tested
            x = out

        axes = tuple(range(x.ndim))
        x.fft(axes=axes, out=out)
        self._inverse_helmholtz_kernel(out, out=out)
        out.ifft(axes=axes, out=out)


def _laplace_kernel(length: int, periodic: bool, pixel_size: float) -> NDArray[np.float64]:
    """This function is called by the DomainController to compute the Fourier-space Laplace kernel for each block.

    It is called twice, first with scale = 1.0 to compute the kernel for computing the norm of V_wrap,
    and then with the actual scale that is used for the Helmholtz equation.
    """
    if periodic:
        kernel_1d = -np.fft.fftfreq(length, d=pixel_size / (2.0 * np.pi)).astype(np.float64) ** 2
    else:
        kernel_1d = laplace_kernel_1d(pixel_size, length)
        kernel_1d = np.fft.fft(kernel_1d).real
        kernel_1d[0] = 0.0  # remove numerical error, if any
    return kernel_1d


@numba.njit(cache=True, fastmath=True)
def _numba_helmholtz_kernel(
    x: np.ndarray, kernel_x: np.ndarray, kernel_y: np.ndarray, kernel_z: np.ndarray, shift: complex, out: np.ndarray
):
    """Applies the operator (L+1)^-1 x."""
    out[:] = x / (1j * (kernel_x + kernel_y + kernel_z) + shift)


@numba.njit(cache=True, fastmath=True)
def _numba_inverse_helmholtz_kernel(
    x: np.ndarray, kernel_x: np.ndarray, kernel_y: np.ndarray, kernel_z: np.ndarray, shift: complex, out: np.ndarray
):
    """Applies the operator (L+1) x."""
    out[:] = x * (1j * (kernel_x + kernel_y + kernel_z) + shift)


_cupy_helmholtz_kernel = cupy.ElementwiseKernel(
    "C x, R kernel_x, R kernel_y, R kernel_z, C shift",
    "C out",
    "out = x / (thrust::complex<R>(0, kernel_x + kernel_y + kernel_z) + shift)",
    "helmholtz_kernel",
)

_cupy_inverse_helmholtz_kernel = cupy.ElementwiseKernel(
    "C x, R kernel_x, R kernel_y, R kernel_z, C shift",
    "C out",
    "out = x * (thrust::complex<R>(0, kernel_x + kernel_y + kernel_z) + shift)",
    "inverse_helmholtz_kernel",
)
