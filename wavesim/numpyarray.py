from typing import Union, Optional, Sequence
from numba import njit
from multipledispatch import dispatch

import numpy as np
from scipy import fft

from .array import (
    array_like,
    scalar,
    scalar,
    Array,
    shape_type,
    _mix,
    _divide,
    _multiply,
    _matmul,
    _scale,
    _inner_product,
    _set,
)


class NumpyArray(Array):
    """Numpy-implementation of the array interface.

    This implementation is not shared, it is only used internally by the numpy engine.
    """

    def __init__(
        self,
        data: Optional[array_like],
        *,
        shape: Optional[shape_type] = None,
        pos: Optional[shape_type] = None,
        copy=True,
        dtype=np.complex64,
    ):
        """Constructs a new NumpyArray.
        Args:
            data: numpy array to copy into the new array
            pos: position of the array in the global array
            copy: if True, the data is copied into the new array. If False and the data is in the correct format, the data array is stored directly
        """
        if data is None:
            self.d = np.empty(shape, dtype=dtype)
        elif np.isscalar(data):
            if shape is None:
                raise ValueError("Shape must be specified for scalar data")
            self.d = np.full(shape, data, dtype=dtype)
        else:
            self.d = np.array(data, dtype=dtype) if copy else data
            if shape is not None and self.d.shape != shape:
                raise ValueError(f"Expected shape {shape}, got {data.shape}")
        if pos is None:
            pos = (0,) * self.d.ndim
        super().__init__(pos, self.d.shape, self.d.dtype)

    def _slice(self, slices: tuple[slice, ...]) -> "NumpyArray":
        subdata = self.d[*slices]
        subpos = tuple(p + s.start for p, s in zip(self.pos, slices))
        return NumpyArray(subdata, pos=subpos, copy=False)

    def gather(self):
        return self.d

    def fft(self, axes: Optional[Sequence[int]] = None):
        """Perform an in-place FFT along the specified axis"""
        fft.fftn(self.d, axes=axes, overwrite_x=True)

    def ifft(self, axes: Optional[Sequence[int]] = None):
        """Perform an in-place inverse FFT along the specified axis"""
        fft.ifftn(self.d, axes=axes, overwrite_x=True)

    def enclosing_circle(self) -> tuple[complex, float]:
        r_min = np.min(self.d.real)
        r_max = np.max(self.d.real)
        i_min = np.min(self.d.imag)
        i_max = np.max(self.d.imag)
        c = (r_min + r_max) / 2 + 1j * (i_min + i_max) / 2
        r = np.max(np.abs(self.d - c))
        return c, r


# Kernels for the numpy engine. These are optimized with numba
# the option fastmath=True enables the use of fused multiply-add functions, which are faster and *more* accurate


@njit(fastmath=True)
def _numba_mix(alpha, a, beta, b, out):
    out[:] = alpha * a + beta * b


@njit(fastmath=True)
def _numpy_scale(alpha, a, offset, out):
    out[:] = alpha * a + offset


@dispatch(NumpyArray, NumpyArray, NumpyArray)
def _divide(a: NumpyArray, b: NumpyArray, out: NumpyArray):
    np.divide(a.d, b.d, out=out.d)


@dispatch(scalar, NumpyArray, scalar, NumpyArray, NumpyArray)
def _mix(alpha: scalar, a: NumpyArray, beta: scalar, b: NumpyArray, out: NumpyArray):
    """Computes out->α·a + β·b."""
    _numba_mix(alpha, a.d, beta, b.d, out.d)


@dispatch(NumpyArray, NumpyArray, NumpyArray)
def _multiply(a: NumpyArray, b: NumpyArray, out: NumpyArray):
    np.multiply(a.d, b.d, out=out.d)


@dispatch(NumpyArray, NumpyArray, int, NumpyArray)
def _matmul(matrix: NumpyArray, x: NumpyArray, axis: int, out: NumpyArray):
    # create a view of both input and output, where the axis over which we don't multiply are
    # squashed to one axis before 'axis', and one axis after 'axis'
    d_in = x.d
    d_shape = np.prod(d_in.shape[:axis]), -1, np.prod(d_in.shape[axis + 1 :])
    d_in = d_in.reshape(d_shape)
    d_out = out.d.reshape(d_shape)
    np.einsum("ba,cad->cbd", matrix.d, d_in, out=d_out)


@dispatch(scalar, NumpyArray, scalar, NumpyArray)
def _scale(alpha: scalar, a: NumpyArray, offset: scalar, out: NumpyArray):
    """Computes α·a + offset"""
    _numpy_scale(alpha, a.d, offset, out.d)


@dispatch(NumpyArray, NumpyArray)
def _inner_product(a: NumpyArray, b: NumpyArray) -> complex:
    retval = np.vdot(a.d, b.d)
    return retval.real if a is b else retval  # remove small imaginary part if present


@dispatch(NumpyArray, np.ndarray)
def _set(a: NumpyArray, value: np.ndarray):
    """Copies data from a numpy array into this Array."""
    assert a.shape == value.shape
    assert a.dtype == value.dtype
    a.d[:] = value


@dispatch(NumpyArray, scalar)
def _set(a: NumpyArray, value: scalar):
    """Sets all elements in the array to the specified scalar value."""
    a.d[:] = value


if __name__ == "__main__":
    # Test the numba engine
    c_ = np.ones(2**12, dtype=np.float64)
    a_ = 2.0 * c_
    _numpy_scale(2.0, a_, 3.0, c_)
    code = list(_numpy_scale.inspect_llvm().values())[0]
    asm = list(_numpy_scale.inspect_asm().values())[0]
    print(f"Using vectorized fused multiply-add:{'vfmadd' in asm}")
    print(f"Using inccurate reciprocal:{'rcp' in asm}")
    print(f"Using inccurate reciprocal square root:{'rsqrt' in asm}")
    pass
