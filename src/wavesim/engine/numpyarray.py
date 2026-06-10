from typing import Any, Sequence, Generator
from numba import njit

import numpy as np
from numpy.typing import NDArray
import scipy

from wavesim.engine import blockarray
from wavesim.engine.array import Backend, scalar, Array
from wavesim.engine.index_utils import shape_like


class NumpyBackend(Backend):
    """The numpy backend for allocating new arrays"""

    def __init__(self, dtype):
        self.dtype = dtype
        self.cdtype = np.complex128 if dtype == np.float64 else np.complex64

    def allocate(
        self,
        data: np.ndarray | scalar | None,
        shape: shape_like | None = None,
        is_complex: bool | None = None,
        copy: bool = True,
    ) -> Array:
        if is_complex is None:
            is_complex = False if data is None else bool(np.iscomplexobj(data))
        return NumpyArray(data, shape=shape, dtype=self.cdtype if is_complex else self.dtype, copy=copy)


class NumpyArray(Array):
    """Numpy-implementation of the array interface.

    This implementation is not shared, it is only used internally by the numpy engine.
    """

    d: NDArray[np.number]  # for type hinting only

    def __init__(
        self,
        data: Array | scalar | NDArray[np.number] | None,
        *,
        shape: shape_like | None = None,
        copy: bool = False,
        dtype=None,
    ):
        """Constructs a new NumpyArray.
        Args:
            data: numpy array to copy into the new array
            shape: shape of the array, only used when data is a scalar, ignored otherwise.
            copy:
                If False (default) and the data is a ndarray of the correct type, the data array is stored directly.
                if True, the data is copied into the new array. This value is ignored for scalars.
            dtype:
        """
        if data is None:
            if shape is None:
                raise ValueError("Shape must be specified when data is a scalar")
            self.d = np.empty(shape, dtype=dtype)
        elif np.isscalar(data):
            if shape is None:
                raise ValueError("Shape must be specified when data is a scalar")
            self.d = np.full(shape, data, dtype=dtype)
        elif isinstance(data, Array):
            data = data.gather()
            self.d = np.array(data, dtype=dtype) if copy else np.asarray(data, dtype=dtype)
        else:
            self.d = np.array(data, dtype=dtype) if copy else np.asarray(data, dtype=dtype)
        super().__init__(shape=self.d.shape, dtype=self.d.dtype)

    def __getitem__(self, slices):  # don't type hint (already done in array.py)
        """Return a view of the array with the specified slices.

        Args:
            numpy-style indexing expression, which can be a single integer or slice, a tuple of integer/slice objects

        Raises:
            IndexError: if the slice is out of bounds
        """
        data = self.d[slices]
        if np.isscalar(data):
            return data  # type: ignore
        else:
            return NumpyArray(data)

    def gather(self) -> NDArray[np.number]:
        return self.d

    def copy_from(self, source):
        if isinstance(source, NumpyArray):
            np.copyto(self.d, source.d)
        elif np.isscalar(source):
            self.d.fill(source)
        elif isinstance(source, np.ndarray):
            np.copyto(self.d, source)
        else:
            raise ValueError(f"Cannot copy from source of type {type(source)}")

    def inner_product(self, other: "NumpyArray") -> complex:
        return complex(np.vdot(self.d, other.d))  # type: ignore

    def divide(self, b: "NumpyArray | scalar", /, *, out: "NumpyArray"):
        for out_, a_, b_ in blocked(out, self, b):
            np.divide(a_, b_, out=out_)

    def add(self, b: "NumpyArray | scalar", /, *, out: "NumpyArray"):
        for out_, a_, b_ in blocked(out, self, b):
            np.add(a_, b_, out=out_)

    def subtract(self, b: "NumpyArray | scalar", /, *, out: "NumpyArray"):
        for out_, a_, b_ in blocked(out, self, b):
            np.subtract(a_, b_, out=out_)

    def mix(self, alpha: scalar, beta: scalar, b: "NumpyArray | scalar", /, *, out: "NumpyArray"):
        """Computes out->α·a + β·b."""
        for out_, a_, alpha_, beta_, b_ in blocked(out, self, alpha, beta, b):
            _numba_mix(alpha_, a_, beta_, b_, out_)

    def lerp(self, b: "NumpyArray | scalar", weight: "NumpyArray | scalar", /, *, out: "NumpyArray"):
        """Computes out->a + weight·(b-a)."""
        for out_, a_, b_, weight_ in blocked(out, self, b, weight):
            _numba_lerp(a_, b_, weight_, out_)

    def multiply(self, b: "NumpyArray | scalar", /, *, out: "NumpyArray"):
        for out_, a_, b_ in blocked(out, self, b):
            np.multiply(a_, b_, out=out_)

    def matmul(self, matrix: "NumpyArray", /, *, axis: int, out: "NumpyArray"):
        """Matrix multiplication along one axis.

        The multiplication is performed along the specified axis, all other axes of the input are untouched.
        All 1-D slices along the specified axis, are left-multiplied by ``matrix``, and stored in the corresponding
        slice of the output array. Requires ``input.shape(axis) == matrix.shape(1)`` and ``output.shape(axis) == matrix.shape(0)``
        """
        # create a view of both input and output, where the axis over which we multiply are
        # moved to second last axis
        d_in = np.moveaxis(self.d, axis, self.d.ndim - 2)
        d_out = np.moveaxis(out.d, axis, self.d.ndim - 2)
        np.matmul(matrix.d, d_in, out=d_out)

    def fft(self, /, *, axes: tuple[int, ...], out: "NumpyArray"):
        """Perform an FFT along the specified axis"""
        # todo: prevent new memory allocation
        if not isinstance(out, NumpyArray):
            raise TypeError("Output must be a NumpyArray")
        out.d = scipy.fft.fftn(self.d, axes=axes, overwrite_x=(self is out))

    def ifft(self, /, *, axes: tuple[int, ...], out: "NumpyArray"):
        """Perform an inverse FFT along the specified axis"""
        # todo: prevent new memory allocation
        if not isinstance(out, NumpyArray):
            raise TypeError("Output must be a NumpyArray")
        out.d = scipy.fft.ifftn(self.d, axes=axes, overwrite_x=(self is out))

    @property
    def is_full(self):
        return True

    def roll_axis(self, count: int = -1):
        d = self.d
        for _ in range(count % self.ndim):
            d = np.moveaxis(d, -1, 0)  # take last axis and prepend to the beginning
        return NumpyArray(d)

    def transpose(
        self, axes: int | Sequence[int | None], *, to: int | Sequence[int] | None = None, ndim: int | None = None
    ) -> Array:

        from_axes, new_axes, shape = self._parse_transpose(axes, to, ndim)
        d = np.expand_dims(self.d.transpose(from_axes), new_axes)
        return NumpyArray(d, shape=shape)

    def enclosing_circle(self, enforce_gain_free=False) -> tuple[complex, float]:
        r_min = np.min(self.d.real)
        r_max = np.max(self.d.real)
        i_min = np.min(self.d.imag)
        i_max = np.max(self.d.imag)
        if enforce_gain_free and i_min < 0:
            raise ValueError("Imaginary part of the array musts be non-negative.")

        c = (r_min + r_max) / 2 + 1j * (i_min + i_max) / 2
        r = np.max(np.abs(self.d - c))
        return complex(c), float(r)


# Kernels for the numpy engine. These are optimized with numba
# the option fastmath=True enables the use of fused multiply-add functions, which are faster and *more* accurate


@njit(fastmath=True)
def _numba_mix(alpha, a, beta, b, out):
    out[:] = alpha * a + beta * b


@njit(fastmath=True)
def _numba_lerp(a, b, weight, out):
    out[:] = a + weight * (b - a)


# @dispatch
# def ifft_normalization(x: NumpyArray, norm: str, /, *, axes: tuple[int, ...], out: NumpyArray):
#     """Perform an inverse FFT along the specified axis"""
#     # todo: prevent new memory allocation
#     if out.shape != x.shape or out.dtype != x.dtype or (out.dtype != np.complex64 and out.dtype != np.complex128):
#         raise ValueError("Output array must have the same shape and dtype as the input array")
#     out.d = scipy.fft.ifftn(x.d, axes=axes, overwrite_x=(x is out), norm=norm)


if __name__ == "__main__":
    # Test the numba engine
    c_ = np.ones(2**12, dtype=np.float64)
    a_ = 2.0 * c_
    _numba_mix(2.0, a_, 3.0, c_, c_)
    code = list(_numba_mix.inspect_llvm().values())[0]
    asm = list(_numba_mix.inspect_asm().values())[0]
    print(f"Using vectorized fused multiply-add:{'vfmadd' in asm}")
    print(f"Using inaccurate reciprocal:{'rcp' in asm}")
    print(f"Using inaccurate reciprocal square root:{'rsqrt' in asm}")
    pass


def raise_(x) -> scalar:
    raise ValueError(f"Invalid input type {x}")


def blocked(
    *args: Array | scalar,
) -> Generator[tuple[NDArray[np.number], *tuple[scalar | NDArray[np.number], ...]], Any, Any]:
    """Helper to allow writing to a BlockArray output and to allow mixing scalar and Array inputs"""
    out = args[0]
    if isinstance(out, NumpyArray):
        yield tuple((a.d if isinstance(a, NumpyArray) else raise_(a)) if isinstance(a, Array) else a for a in args)  # type: ignore
    elif isinstance(out, blockarray.BlockArray):
        all_blocks = list(blockarray.blocked(out, *args[1:]))
        for blocks in all_blocks:
            yield tuple(b.d if isinstance(b, NumpyArray) else b for b in blocks)  # type: ignore
    else:
        raise ValueError("Output array must be a NumpyArray")
