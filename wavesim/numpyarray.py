from numbers import Number
from typing import Optional, Sequence, Iterable, Union
from numba import njit

import numpy as np
from scipy import fft

from .array import array_like, scalar, Array, dispatch
from wavesim.index_utils import shape_like, Shape


class NumpyArray(Array):
    """Numpy-implementation of the array interface.

    This implementation is not shared, it is only used internally by the numpy engine.
    """

    def __init__(
        self,
        data: array_like | None,
        *,
        shape: shape_like | None = None,
        pos: shape_like | None = None,
        copy=True,
        dtype=np.complex64,
    ):
        """Constructs a new NumpyArray.
        Args:
            data: numpy array to copy into the new array
            pos: position of the array in the global array
            copy: if True, the data is copied into the new array. If False and the data is in the correct format, the data array is stored directly
        """
        if data is None or np.isscalar(data):
            if shape is None:
                raise ValueError("Shape must be specified for scalar data")
            np_shape = np.ma.filled(shape, 1)  # treat broadcast dimensions as 1
            self.d = np.empty(np_shape, dtype=dtype) if data is None else np.full(np_shape, data, dtype=dtype)
        else:
            self.d = np.array(data, dtype=dtype) if copy else data
            if shape is None:
                shape = self.d.shape
            elif not Shape(shape).writable_from_np(self.d.shape):
                raise ValueError(f"Expected shape {shape}, got {data.shape}")
        super().__init__(pos=pos, shape=shape, dtype=self.d.dtype)

    def _slice(self, slices: tuple[slice, ...]) -> "NumpyArray":
        subdata = self.d[*slices]
        subpos = tuple(p + s.start for p, s in zip(self.pos, slices))
        return NumpyArray(subdata, pos=subpos, copy=False)

    def gather(self):
        return self.d

    def move(self, by: shape_like) -> Array:
        return NumpyArray(self.d, pos=np.add(self.pos, by), copy=False)

    def transpose(
        self, axes: int | Iterable[int], to: int | Iterable[int] | None = None, ndim: int | None = None
    ) -> Array:

        from_axes, new_axes, all_axes = self._parse_transpose(axes, to, ndim)

        d = np.expand_dims(self.d.transpose(from_axes), new_axes)
        p = [self.pos[a] if a != Shape.broadcast else Shape.broadcast for a in all_axes]
        s = [self.shape[a] if a != Shape.broadcast else Shape.broadcast for a in all_axes]

        return NumpyArray(d, pos=p, shape=s, copy=False)

    def fft(self, axes: Sequence[int] | None = None):
        """Perform an in-place FFT along the specified axis"""
        fft.fftn(self.d, axes=axes, overwrite_x=True)

    def ifft(self, axes: Sequence[int] | None = None):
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


@njit(fastmath=True)
def _numba_lerp(a, b, weight, out):
    out[:] = a + weight * (b - a)


@dispatch
def divide(a: NumpyArray, b: NumpyArray, /, *, out: NumpyArray):
    np.divide(a.d, b.d, out=out.d)


@dispatch
def mix(alpha: scalar, a: NumpyArray, beta: scalar, b: NumpyArray, /, *, out: NumpyArray):
    """Computes out->α·a + β·b."""
    _numba_mix(alpha, a.d, beta, b.d, out.d)


@dispatch
def lerp(a: NumpyArray, b: NumpyArray, weight: NumpyArray, /, *, out: NumpyArray):
    """Computes out->a + weight·(b-a)."""
    _numba_lerp(a.d, b.d, weight.d, out.d)


@dispatch
def lerp(a: Number, b: NumpyArray, weight: NumpyArray, /, *, out: NumpyArray):
    """Computes out->a + weight·(b-a)."""
    _numba_lerp(a, b.d, weight.d, out.d)


@dispatch
def lerp(a: NumpyArray, b: Number, weight: NumpyArray, /, *, out: NumpyArray):
    """Computes out->a + weight·(b-a)."""
    _numba_lerp(a.d, b, weight.d, out.d)


@dispatch
def multiply(a: NumpyArray, b: NumpyArray, /, *, out: NumpyArray):
    np.multiply(a.d, b.d, out=out.d)


@dispatch
def matmul(matrix: NumpyArray, x: NumpyArray, axis: int, /, *, out: NumpyArray):
    # create a view of both input and output, where the axis over which we don't multiply are
    # squashed to one axis before 'axis', and one axis after 'axis'
    d_in = x.d
    d_shape = np.prod(d_in.shape[:axis]), -1, np.prod(d_in.shape[axis + 1 :])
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
    if not out.shape.writable_from_np(value.shape):
        raise ValueError(f"Input has invalid shape {value.shape} for output with shape {out.shape}")
    assert out.dtype == value.dtype
    out.d[:] = value


@dispatch
def copy(value: scalar, /, *, out: NumpyArray):
    """Sets all elements in the array to the specified scalar value."""
    out.d[:] = value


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
