import math
from typing import Sequence
from numba import njit

import numpy as np
import scipy

from .array import array_like, scalar, Array, dispatch
from .index_utils import shape_like


class NumpyArray(Array):
    """Numpy-implementation of the array interface.

    This implementation is not shared, it is only used internally by the numpy engine.
    """

    def __init__(
        self,
        data: array_like | None,
        *,
        shape: shape_like | None = None,
        copy=True,
        dtype=None,
    ):
        """Constructs a new NumpyArray.
        Args:
            data: numpy array to copy into the new array
            shape: shape of the array, only used when data is a scalar, ignored otherwise.
            copy: if True, the data is copied into the new array. If False and the data is in the correct format, the data array is stored directly
        """
        if data is None or np.isscalar(data):
            if data is None and dtype is None:
                dtype = np.complex64  # default for new empty arrays
            if shape is None:
                raise ValueError("shape must be specified when data is a scalar")
            self.d = np.empty(shape, dtype=dtype) if data is None else np.full(shape, data, dtype=dtype)
        else:
            self.d = np.array(data, dtype=dtype, copy=copy)
            shape = self.d.shape
        super().__init__(shape=shape, dtype=self.d.dtype)

    def _slice(self, slices: tuple[slice, ...]) -> "NumpyArray":
        subdata = self.d[*slices]
        return NumpyArray(subdata, copy=False)

    def gather(self):
        return self.d

    @property
    def is_full(self):
        return True

    #    def move(self, by: shape_like) -> Array:
    #       return NumpyArray(self.d, copy=False)

    def transpose(
        self, axes: int | Sequence[int | None], to: int | Sequence[int] | None = None, ndim: int | None = None
    ) -> Array:

        from_axes, new_axes, shape = self._parse_transpose(axes, to, ndim)
        d = np.expand_dims(self.d.transpose(from_axes), new_axes)

        return NumpyArray(d, shape=shape, copy=False)

    def enclosing_circle(self) -> tuple[complex, float]:
        r_min = np.min(self.d.real)
        r_max = np.max(self.d.real)
        i_min = np.min(self.d.imag)
        i_max = np.max(self.d.imag)
        c = (r_min + r_max) / 2 + 1j * (i_min + i_max) / 2
        r = np.max(np.abs(self.d - c))
        return complex(c), float(r)


# Kernels for the numpy engine. These are optimized with numba
# the option fastmath=True enables the use of fused multiply-add functions, which are faster and *more* accurate


@njit(fastmath=True)
def _numba_mix(alpha, a, beta, b, out):
    out[:] = alpha * a + beta * b


@njit(fastmath=True)
def _numpy_scale(alpha, a, offset, out):
    out[:] = alpha * a + offset


@njit(fastmath=True)
def _numba_lerp(a, b, weight, out):
    out[:] = a + weight * (b - a)


@dispatch
def divide(a: NumpyArray | scalar, b: NumpyArray | scalar, /, *, out: NumpyArray):
    np.divide(_get_value(a), _get_value(b), out=out.d)


@dispatch
def mix(alpha: scalar, a: NumpyArray | scalar, beta: scalar, b: NumpyArray | scalar, /, *, out: NumpyArray):
    """Computes out->α·a + β·b."""
    _numba_mix(alpha, _get_value(a), beta, _get_value(b), out.d)


@dispatch
def lerp(a: NumpyArray | scalar, b: NumpyArray | scalar, weight: NumpyArray | scalar, /, *, out: NumpyArray):
    """Computes out->a + weight·(b-a)."""
    _numba_lerp(_get_value(a), _get_value(b), _get_value(weight), out.d)


@dispatch
def multiply(a: NumpyArray | scalar, b: NumpyArray | scalar, /, *, out: NumpyArray):
    np.multiply(_get_value(a), _get_value(b), out=out.d)


@dispatch
def matmul(matrix: NumpyArray, x: NumpyArray, axis: int, /, *, out: NumpyArray):
    # create a view of both input and output, where the axis over which we don't multiply are
    # squashed to one axis before 'axis', and one axis after 'axis'
    d_in = x.d
    d_shape = math.prod(d_in.shape[:axis]), -1, math.prod(d_in.shape[axis + 1 :])
    d_in = d_in.reshape(d_shape)
    d_out = out.d.reshape(d_shape)
    np.einsum("ba,cad->cbd", matrix.d, d_in, out=d_out)


@dispatch
def scale(alpha: scalar, a: NumpyArray, offset: scalar, /, *, out: NumpyArray):
    """Computes α·a + offset"""
    _numpy_scale(alpha, a.d, offset, out.d)


@dispatch
def inner_product(a: NumpyArray, b: NumpyArray, /) -> complex:
    retval = np.vdot(a.d, b.d)
    return retval.real if a is b else retval  # remove small imaginary part if present


@dispatch
def copy(value: np.ndarray, /, *, out: NumpyArray):
    """Copies data from a numpy array into this Array."""
    out.d[:] = value


@dispatch
def copy(value: scalar, /, *, out: NumpyArray):
    """Sets all elements in the array to the specified scalar value."""
    out.d.fill(value)


@dispatch
def fft(x: NumpyArray, /, *, axes: tuple[int, ...], out: NumpyArray):
    """Perform an FFT along the specified axis"""
    # todo: prevent new memory allocation
    if out.shape != x.shape or out.dtype != x.dtype or (out.dtype != np.complex64 and out.dtype != np.complex128):
        raise ValueError(
            f"Output array {x.shape, x.dtype} must have the same shape"
            f" and dtype as the input array {out.shape, out.dtype}, and both dtypes must be complex."
        )
    out.d = scipy.fft.fftn(x.d, axes=axes, overwrite_x=(x is out))


@dispatch
def ifft(x: NumpyArray, /, *, axes: tuple[int, ...], out: NumpyArray):
    """Perform an inverse FFT along the specified axis"""
    # todo: prevent new memory allocation
    if out.shape != x.shape or out.dtype != x.dtype or (out.dtype != np.complex64 and out.dtype != np.complex128):
        raise ValueError("Output array must have the same shape and dtype as the input array")
    out.d = scipy.fft.ifftn(x.d, axes=axes, overwrite_x=(x is out))


if __name__ == "__main__":
    # Test the numba engine
    c_ = np.ones(2**12, dtype=np.float64)
    a_ = 2.0 * c_
    _numpy_scale(2.0, a_, 3.0, c_)
    code = list(_numpy_scale.inspect_llvm().values())[0]
    asm = list(_numpy_scale.inspect_asm().values())[0]
    print(f"Using vectorized fused multiply-add:{'vfmadd' in asm}")
    print(f"Using inaccurate reciprocal:{'rcp' in asm}")
    print(f"Using inaccurate reciprocal square root:{'rsqrt' in asm}")
    pass


def _get_value(x: NumpyArray | scalar) -> np.ndarray | scalar:
    return x.d if isinstance(x, NumpyArray) else x
