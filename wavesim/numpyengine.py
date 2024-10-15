from typing import Union, Optional, Sequence
from numba import njit

import numpy as np
from scipy import fft

from . import multiengine
from .engine import array_like, scalar, Array, Engine, shape_type


class NumpyArray(Array):
    """Numpy-implementation of the array interface.

    This implementation is not shared, it is only used internally by the numpy engine.
    """

    def __init__(self, data: np.ndarray, pos=None, copy=True):
        """Constructs a new NumpyArray.
        Args:
            data: numpy array to copy into the new array
            pos: position of the array in the global array
            copy: if True, the data is copied into the new array. If False and the data is in the correct format, the data array is stored directly
        """
        if pos is None:
            pos = (0,) * data.ndim
        super().__init__(pos, data.shape, _numpy_engine)

        self.d = np.array(data) if copy else np.asarray(data)

    def _slice(self, slices: Sequence[slice]) -> "NumpyArray":
        subdata = self.d[*slices]
        subpos = tuple(p + s.start for p, s in zip(self.pos, slices))
        return NumpyArray(subdata, subpos, copy=False)

    def set(self, value: Union["NumpyArray", array_like]):
        if isinstance(value, NumpyArray):
            self.d[:] = value.d
        else:
            self.d[:] = value

    def gather(self):
        return self.d


class NumpyEngine(Engine):
    """Engine for the numpy backend"""

    def matmul(self, matrix: NumpyArray, x: NumpyArray, axis: int, *, out: NumpyArray):
        # create a view of both input and output, where the axis over which we don't multiply are
        # squashed to one axis before 'axis', and one axis after 'axis'
        d_in = x.d
        d_shape = np.prod(d_in.shape[:axis]), -1, np.prod(d_in.shape[axis + 1 :])
        d_in = d_in.reshape(d_shape)
        d_out = out.d.reshape(d_shape)
        np.einsum("ba,cad->cbd", matrix.d, d_in, out=d_out)

    def mix(
        self,
        alpha: complex,
        a: NumpyArray,
        beta: complex,
        b: NumpyArray,
        out: NumpyArray,
    ):
        """Computes out->α·a + β·b."""
        _mix(alpha, a.d, beta, b.d, out.d)

    def scale(self, alpha: scalar, a: NumpyArray, *, offset: scalar = 0.0, out: NumpyArray):
        """Computes α·a + offset"""
        _scale(alpha, a.d, offset, out.d)

    def inner_product(self, a: NumpyArray, b: NumpyArray) -> complex:
        retval = np.vdot(a.d, b.d)
        return retval.real if a is b else retval  # remove small imaginary part if present

    def allocate(
        self,
        data: Optional[array_like],
        *,
        shape: Optional[shape_type] = None,
        pos: Optional[shape_type] = None,
    ) -> Array:
        """Allocates new memory and optionally fill it with data from a numpy array or scalar

        Args:
            shape: shape of the array
            data: data to fill the array with. If None, the array is uninitialized. If a scalar, the array is filled with this scalar. If a numpy array, this data is copied into the new array.
        """
        dtype = np.complex64

        if data is None:
            d = np.empty(shape, dtype=dtype)
        elif np.isscalar(data):
            d = np.full(shape, data, dtype=dtype)
        else:
            d = np.asarray(data, dtype=dtype)
            if shape is not None and d.shape != shape:
                raise ValueError(f"Expected shape {shape}, got {data.shape}")

        return NumpyArray(d, pos)

    def edges(self, x: NumpyArray, widths: Sequence[int]):
        def compute_slice(dd) -> tuple[slice, ...]:
            if dd % 2 == 0:
                return (slice(None),) * dd // 2 + (slice(0, widths[dd]),)
            else:
                return (slice(None),) * dd // 2 + (slice(-widths[dd], None),)

        return x.d(*[compute_slice(dd) for dd in range(len(widths))])

    def enclosing_circle(self, x: NumpyArray) -> tuple[complex, float]:
        r_min = np.min(x.d.real)
        r_max = np.max(x.d.real)
        i_min = np.min(x.d.imag)
        i_max = np.max(x.d.imag)
        c = (r_min + r_max) / 2 + 1j * (i_min + i_max) / 2
        r = np.max(np.abs(x.d - c))
        return c, r

    def multiply(self, a: NumpyArray, b: NumpyArray, out: NumpyArray):
        np.multiply(a.d, b.d, out=out.d)

    def convolve(self, x: NumpyArray, kernel: NumpyArray, *, out: NumpyArray):
        if kernel is out:
            raise ValueError("The output array must be different from the kernel")
        if x is not out:
            np.copyto(out.d, x.d)

        fft.fftn(out.d, overwrite_x=True)
        out.d *= kernel.d
        fft.ifftn(out.d, overwrite_x=True)

    def deconvolve(self, x: NumpyArray, kernel: NumpyArray, *, out: NumpyArray):
        if kernel is out:
            raise ValueError("The output array must be different from the kernel")
        if x is not out:
            np.copyto(out.d, x.d)

        fft.fftn(out.d, overwrite_x=True)
        out.d /= kernel.d
        fft.ifftn(out.d, overwrite_x=True)


# Kernels for the numpy engine. These are optimized with numba
# the option fastmath=True enables the use of fused multiply-add functions, which are faster and *more* accurate


@njit(fastmath=True)
def _mix(alpha, a, beta, b, out):
    out[:] = alpha * a + beta * b


@njit(fastmath=True)
def _scale(alpha, a, offset, out):
    out[:] = alpha * a + offset


if __name__ == "__main__":
    # Test the numba engine
    c_ = np.ones(2**12, dtype=np.float64)
    a_ = 2.0 * c_
    _scale(2.0, a_, 3.0, c_)
    code = list(_scale.inspect_llvm().values())[0]
    asm = list(_scale.inspect_asm().values())[0]
    print(f"Using vectorized fused multiply-add:{'vfmadd' in asm}")
    print(f"Using inccurate reciprocal:{'rcp' in asm}")
    print(f"Using inccurate reciprocal square root:{'rsqrt' in asm}")
    pass


_numpy_engine = NumpyEngine()  # singleton engine instance
