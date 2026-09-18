from typing import Callable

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

    _kernel: Callable[[NumpyArray | CupyArray, NumpyArray | CupyArray], None]
    _inverse_kernel: Callable[[NumpyArray | CupyArray, NumpyArray | CupyArray], None]
    pre_scale: float
    post_scale: complex
    shift: complex

    def __init__(
        self,
        *,
        permittivity: Medium,
        wavelength: float,
    ):
        if permittivity.blocked:
            raise ValueError("Blocked media are not supported. Please use HelmholtzSplit instead.")

        super().__init__(medium=permittivity, vector_shape=permittivity.full_shape)
        self._medium.check_pixel_size(wavelength / np.sqrt(permittivity.max_abs_permittivity))

        self.wavelength = wavelength
        self.k02 = (2.0 * np.pi / self.wavelength) ** 2
        pre_scale, post_scale, shift = self._medium._scale(base_scale=-0.95j)
        assert pre_scale == 1.0

        # self.k02 is (not included in the medium scaling, so we need to divide by it here)
        self.pre_scale = 1.0
        self.source_scale = -1.0
        self.post_scale = complex(post_scale) / self.k02  # type: ignore _scale is guarenteed to return scalars here
        self.shift: complex = complex(shift)  # type: ignore _scale is guarenteed to return scalars here

        # Construct the propagator kernels, which are just the scaled k-space coordinates
        k_scale = -(1.0j * self.post_scale).real
        self.kernels = tuple(
            self.backend.allocate(
                k_scale * _laplace_kernel(self.full_shape[d], self.periodic[d], self.pixel_size[d])
            ).roll_axis(d + 1, ndim=self.ndim)
            for d in range(self.ndim)
        )

        # select the proper kernels for this backend
        if isinstance(self.backend, NumpyBackend):
            kx, ky, kz = tuple(k.d for k in self.kernels)  # type: ignore
            self._kernel = lambda x, out: _numba_helmholtz_kernel(x.d, kx, ky, kz, self.shift, x.d.size, out.d)
            self._inverse_kernel = lambda x, out: _numba_inverse_helmholtz_kernel(
                x.d, kx, ky, kz, self.shift, x.d.size, out.d
            )
        elif isinstance(self.backend, CupyBackend):
            kx, ky, kz = tuple(k.d for k in self.kernels)  # type: ignore
            self._kernel = lambda x, out: _cupy_helmholtz_kernel(x.d, kx, ky, kz, self.shift, x.d.size, out.d)
            self._inverse_kernel = lambda x, out: _cupy_inverse_helmholtz_kernel(
                x.d, kx, ky, kz, self.shift, x.d.size, out.d
            )
        else:
            raise ValueError(f"Unsupported backend {type(self.backend)}")

    def medium(self, x: Array, /, *, out: Array):
        self._medium.apply(x, out=out)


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
    x: np.ndarray,
    kernel_x: np.ndarray,
    kernel_y: np.ndarray,
    kernel_z: np.ndarray,
    shift: complex,
    numel: int,
    out: np.ndarray,
):
    """Applies the operator (L+1)^-1 x."""
    out[:] = x / (1j * (kernel_x + kernel_y + kernel_z) + shift) / numel


@numba.njit(cache=True, fastmath=True)
def _numba_inverse_helmholtz_kernel(
    x: np.ndarray,
    kernel_x: np.ndarray,
    kernel_y: np.ndarray,
    kernel_z: np.ndarray,
    shift: complex,
    numel: int,
    out: np.ndarray,
):
    """Applies the operator (L+1) x."""
    out[:] = x * (1j * (kernel_x + kernel_y + kernel_z) + shift) / numel


_cupy_helmholtz_kernel = cupy.ElementwiseKernel(
    "C x, R kernel_x, R kernel_y, R kernel_z, C shift, int32 numel",
    "C out",
    "out = x / (thrust::complex<R>(0, kernel_x + kernel_y + kernel_z) + shift) / (C)numel",
    "helmholtz_kernel",
)

_cupy_inverse_helmholtz_kernel = cupy.ElementwiseKernel(
    "C x, R kernel_x, R kernel_y, R kernel_z, C shift, int32 numel",
    "C out",
    "out = x * (thrust::complex<R>(0, kernel_x + kernel_y + kernel_z) + shift) / (C)numel",
    "inverse_helmholtz_kernel",
)
