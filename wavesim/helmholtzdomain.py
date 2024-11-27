import numpy as np
import numba
import cupy

from wavesim.engine import (
    dispatch,
    NumpyArray,
    Array,
    CupyArray,
)
from .engine.array import Factory
from .wrapcorrecteddomain import WrapCorrectedDomain


# array has methods:
# get: return data as np array
# set: set data from np array or scalar
# mix: replace data by α·self + β·y. Has option for specifying an offset index for array y (which can be smaller than x)
# convolve: fast convolution with specified kernel
# edges: return 6-tuple with edge slices of specified width
# matmul: matrix multiplication with specified matrix along specified axis


class HelmholtzDomain(WrapCorrectedDomain):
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
        boundary_width: int = 8,
    ):
        super().__init__(
            shape=permittivity.shape,
            propagator_kernel=_helmholtz_kernel,
            inverse_propagator_kernel=_inverse_helmholtz_kernel,
            permittivity=permittivity,
            pixel_size=pixel_size,
            wavelength=wavelength,
            allocator=permittivity.factory().to_complex(),
            periodic=periodic,
            boundary_width=boundary_width,
        )


@dispatch
def _helmholtz_kernel(
    x: NumpyArray, kernel_x: NumpyArray, kernel_y: NumpyArray, kernel_z: NumpyArray, /, *, out: NumpyArray
):
    """Applies the operator (L+1)^-1 x."""
    if kernel_x.shape != (x.shape[0],) or kernel_y.shape != (x.shape[1],) or kernel_z.shape != (x.shape[2],):
        raise ValueError("Kernel sizes do not match the input array size")
    _numba_helmholtz_kernel(x.d, kernel_x.d, kernel_y.d, kernel_z.d, out.d)


@dispatch
def _helmholtz_kernel(
    x: CupyArray, kernel_x: CupyArray, kernel_y: CupyArray, kernel_z: CupyArray, /, *, out: CupyArray
):
    """Applies the operator (L+1)^-1 x."""
    if kernel_x.shape != (x.shape[0],) or kernel_y.shape != (x.shape[1],) or kernel_z.shape != (x.shape[2],):
        raise ValueError("Kernel sizes do not match the input array size")
    _cupy_helmholtz_kernel(x.d, kernel_x.d, kernel_y.d, kernel_z.d, out.d)


@dispatch
def _inverse_helmholtz_kernel(
    x: NumpyArray, kernel_x: NumpyArray, kernel_y: NumpyArray, kernel_z: NumpyArray, /, *, out: NumpyArray
):
    """Applies the operator (L+1) x."""
    _numba_inverse_helmholtz_kernel(x.d, kernel_x.d, kernel_y.d, kernel_z.d, out.d)


@dispatch
def _inverse_helmholtz_kernel(
    x: CupyArray, kernel_x: CupyArray, kernel_y: CupyArray, kernel_z: CupyArray, /, *, out: CupyArray
):
    """Applies the operator (L+1) x."""
    _cupy_inverse_helmholtz_kernel(x.d, kernel_x.d, kernel_y.d, kernel_z.d, out.d)


@numba.njit
def _numba_helmholtz_kernel(
    x: np.ndarray, kernel_x: np.ndarray, kernel_y: np.ndarray, kernel_z: np.ndarray, out: np.ndarray
):
    """Applies the operator (L+1)^-1 x."""
    for i in range(x.shape[0]):
        for j in range(x.shape[1]):
            for k in range(x.shape[2]):
                out[i, j, k] = x[i, j, k] / (kernel_x[i] + kernel_y[j] + kernel_z[k])


@numba.njit
def _numba_inverse_helmholtz_kernel(
    x: np.ndarray, kernel_x: np.ndarray, kernel_y: np.ndarray, kernel_z: np.ndarray, out: np.ndarray
):
    """Applies the operator (L+1) x."""
    for i in range(x.shape[0]):
        for j in range(x.shape[1]):
            for k in range(x.shape[2]):
                out[i, j, k] = x[i, j, k] * (kernel_x[i] + kernel_y[j] + kernel_z[k])


_cupy_helmholtz_kernel = cupy.ElementwiseKernel(
    "T x, T kernel_x, T kernel_y, T kernel_z, T out",
    "",
    "out = x / (kernel_x + kernel_y + kernel_z)",
    "helmholtz_kernel",
)

_cupy_inverse_helmholtz_kernel = cupy.ElementwiseKernel(
    "T x, T kernel_x, T kernel_y, T kernel_z, T out",
    "",
    "out = x * (kernel_x + kernel_y + kernel_z)",
    "inverse_helmholtz_kernel",
)
