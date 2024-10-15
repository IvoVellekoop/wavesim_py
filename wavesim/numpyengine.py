from typing import Union, Optional, Sequence
from numba import njit

import numpy as np
from scipy import fft

from .engine import array_like, scalar, Array, shape_type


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
            self.d = np.asarray(data, dtype=dtype) if copy else data
            if shape is not None and self.d.shape != shape:
                raise ValueError(f"Expected shape {shape}, got {data.shape}")
        if pos is None:
            pos = (0,) * self.d.ndim
        super().__init__(pos, self.d.shape)

    def _slice(self, slices: Sequence[slice]) -> "NumpyArray":
        subdata = self.d[*slices]
        subpos = tuple(p + s.start for p, s in zip(self.pos, slices))
        return NumpyArray(subdata, pos=subpos, copy=False)

    def set(self, value: Union["NumpyArray", array_like]):
        if isinstance(value, NumpyArray):
            self.d[:] = value.d
        else:
            self.d[:] = value

    def gather(self):
        return self.d

    def matmul(self, matrix: "NumpyArray", x: "NumpyArray", axis: int):
        # create a view of both input and output, where the axis over which we don't multiply are
        # squashed to one axis before 'axis', and one axis after 'axis'
        assert matrix.shape[1] == x.shape[axis]
        assert self.shape == x.shape[:axis] + (matrix.shape[0],) + x.shape[axis + 1 :]
        assert matrix.pos == (0, 0)
        self.pos = x.pos

        d_in = x.d
        d_shape = np.prod(d_in.shape[:axis]), -1, np.prod(d_in.shape[axis + 1 :])
        d_in = d_in.reshape(d_shape)
        d_out = self.d.reshape(d_shape)
        np.einsum("ba,cad->cbd", matrix.d, d_in, out=d_out)

    def mix(self, alpha: complex, a: Array, beta: complex, b: Array):
        """Computes out->α·a + β·b."""
        assert a.shape == b.shape == self.shape
        assert a.pos == b.pos
        self.pos = a.pos

        if a.is_multi and b.is_multi:
            self.set(0.0)
            self.mix(alpha, self, beta, b)
        elif a.is_multi and not b.is_multi:
            self.mix(beta, b, alpha, a)
        elif b.is_multi and not a.is_multi:
            if not (a is self and alpha == 1.0):
                self.scale(alpha, a)  # α·a->self
            for subarray in b:
                o = self[subarray.slices]
                o.mix(alpha, o, beta, subarray)
            return

        _mix(alpha, a.d, beta, b.d, self.d)

    def scale(self, alpha: scalar, a: "NumpyArray", *, offset: scalar = 0.0):
        """Computes α·a + offset"""
        assert a.shape == self.shape
        self.pos = a.pos

        _scale(alpha, a.d, offset, self.d)

    def inner_product(self, b: "NumpyArray") -> complex:
        assert self.shape == b.shape
        assert self.pos == b.pos

        retval = np.vdot(self.d, b.d)
        return retval.real if self is b else retval  # remove small imaginary part if present

    def edges(self, widths: Sequence[int]):
        def compute_slice(dd) -> tuple[slice, ...]:
            if dd % 2 == 0:
                return (slice(None),) * dd // 2 + (slice(0, widths[dd]),)
            else:
                return (slice(None),) * dd // 2 + (slice(-widths[dd], None),)

        return self.d(*[compute_slice(dd) for dd in range(len(widths))])

    def enclosing_circle(self) -> tuple[complex, float]:
        r_min = np.min(self.d.real)
        r_max = np.max(self.d.real)
        i_min = np.min(self.d.imag)
        i_max = np.max(self.d.imag)
        c = (r_min + r_max) / 2 + 1j * (i_min + i_max) / 2
        r = np.max(np.abs(self.d - c))
        return c, r

    def multiply(self, a: "NumpyArray", b: "NumpyArray"):
        assert a.shape == b.shape == self.shape
        assert a.pos == b.pos
        self.pos = a.pos

        np.multiply(a.d, b.d, out=self.d)

    def divide(self, a: "NumpyArray", b: "NumpyArray"):
        assert a.shape == b.shape == self.shape
        assert a.pos == b.pos
        self.pos = a.pos

        np.divide(a.d, b.d, out=self.d)

    def fft(self, axes: Optional[Sequence[int]] = None):
        """Perform an in-place FFT along the specified axis"""
        fft.fftn(self.d, axes=axes, overwrite_x=True)

    def ifft(self, axes: Optional[Sequence[int]] = None):
        """Perform an in-place inverse FFT along the specified axis"""
        fft.ifftn(self.d, axes=axes, overwrite_x=True)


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
