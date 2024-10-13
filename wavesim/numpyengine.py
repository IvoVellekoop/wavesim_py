from abc import ABC, abstractmethod
from typing import Union, Optional, Sequence
from numba import njit

import numpy as np
from scipy import fft

scalar = Union[float, complex]
array_like = Union[np.ndarray, scalar]
sparse_data = tuple[tuple[tuple[int, ...], array_like], ...]


class Array(ABC):
    """Array interface, common for all backends

    An array is basically an opaque structure that is only accessed by the engine that created it.
    """

    sparse: bool
    shape: tuple[int, ...]

    @abstractmethod
    def gather(self):
        """Return the data as a numpy array"""
        ...

    @property
    def dense(self):
        return not self.sparse


class Engine(ABC):
    """Engine interface, common for all backends

    The engine is responsible for performing the actual computations on the data.
    There are different engines for different backends (numpy, pytorch, etc.)
    The engine supports  low-level operations, such as matrix multiplication, addition, etc.
    It does not 'know' anything about the specific system that is solved, or about domain decomposition,
    or the type of algorithm that is used.

    Some compound operations are provided. These have a default implementation in the Engine base class.
    For performance, a subclass of Engine can override these compound operations with a more efficient implementation.
    """

    @abstractmethod
    def matmul(self, matrix: Array, x: Array, axis: int, *, out: Array):
        """Matrix multiplication with specified matrix along specified axis
        Args:
            matrix: matrix (N × Μ) to multiply with
            x: input data
            axis: axis along which to multiply. The dimension of this axis must match the number of columns in the matrix (Μ)
            out: output array. The shape of this array must match the input array, except for the specified axis, which will have size N
        Returns:
            The result of the matrix multiplication, with the specified axis now having size N
        """
        ...

    @abstractmethod
    def mix(self, alpha: scalar, a: Array, beta: scalar, b: Array, *, out: Array):
        """Computes α·a + β·b
        This is the only function that can handle sparse data, and only in the first argument.
        """
        ...

    @abstractmethod
    def inner_product(self, a: Array, b: Array) -> complex:
        """Computes the inner product of two arrays (squashed to vectors)

        The multi-dimensional arrays are flattened before computing the inner product..
        The inner product is linear in the second argument (b), and conjugate-linear in the first argument (a).
        When a is b, the result is guaranteed to be real.
        """
        ...

    @abstractmethod
    def convolve(self, x: Array, kernel: Array, *, out: Array):
        """Computes the convolution x * y through a fast convolution.

        out = F⁻¹(F(x) · F(y))
        """
        ...

    @abstractmethod
    def deconvolve(self, x: Array, kernel: Array, *, out: Array):
        """Computes the deconvolution of x by y through a fast convolution

        out = F⁻¹(F(x) / F(y))
        """

    @abstractmethod
    def allocate(self, shape: tuple[int, ...], data: Optional[array_like] = None) -> Array:
        """Allocates new memory and optionally fill it with data from a numpy array or scalar

        Args:
            shape: shape of the array
            data: data to fill the array with. If None, the array is uninitialized. If a scalar, the array is filled with this scalar
        """

    @abstractmethod
    def enclosing_circle(self, x: Array) -> tuple[complex, float]:
        """Computes a circle enclosing all complex values in the array

        The circle does not need to be the smallest enclosing circle. It just should be large enough to contain all values:

        max |x-c| ≤ r

        Returns:
            (c:complex, r:float) the center and radius of the circle
        """
        ...

    @abstractmethod
    def edges(self, x: Array, widths: Sequence[int]):
        """Return the edge slices of the array

        This operation does not make a copy of the data, but returns a view.
        Writing to the edges will modify the original data.

        Args:
            widths: tuple of the widths of the edges, with two elements ('left' and 'right) per dimension
        """
        ...

    def add(self, a: Array, b: Array, *, out: Array):
        """Computes a + b"""
        # default implementation
        self.mix(1.0, a, 1.0, b, out=out)

    def subtract(self, a: Array, b: Array, *, out: Array):
        """Computes a - b"""
        # default implementation
        self.mix(1.0, a, -1.0, b, out=out)

    def scale(self, alpha: scalar, a: Array, *, offset: scalar = 0.0, out: Array):
        """Computes α·a + offset"""
        ...

    @abstractmethod
    def multiply(self, a: Array, b: Array, out: Array):
        """Element-wise multiplication."""
        ...

    @abstractmethod
    def sparse(self, data: sparse_data, shape: tuple[int, ...]) -> Array: ...


class NumpyArray(Array):
    """Numpy-implementation of the array interface.

    This implementation is not shared, it is only used internally by the numpy engine.
    """

    def __init__(self, engine, data: np.ndarray):
        self.engine = engine
        self.d = data

    @property
    def sparse(self):
        return False

    @property
    def shape(self):
        return self.d.shape

    def gather(self):
        return self.d

    def to_dense(self):
        return self


class NumpySparse(Array):
    """Numpy-implementation of the array interface.

    This implementation is not shared, it is only used internally by the numpy engine.
    """

    def __init__(self, engine, data: sparse_data, shape: tuple[int, ...]):
        self.engine = engine
        self.shape = shape
        # convert the position-value pairs to slices-value pairs
        sd = []
        for pos, value in data:
            slices = []
            value_shape = value.shape if not np.isscalar(value) else (1,) * len(pos)
            for p, vs, s in zip(pos, value_shape, shape):
                if p < 0 or p + vs > s:
                    raise ValueError(f"Position {pos} with size {value_shape} is out of bounds for shape {shape}")
                slices.append(slice(p, p + vs))
            sd.append((tuple(slices), value))
        self.sd = tuple(sd)

    @property
    def sparse(self):
        return True

    @property
    def dense(self):
        return False

    def gather(self):
        return self.to_dense().d

    def to_dense(self):
        d = self.engine.allocate(self.shape, 0.0)
        self.engine.mix(1.0, d, 1.0, self, out=d)  # mix in
        return d


class NumpyEngine(Engine):
    """Engine for the numpy backend"""

    def matmul(self, matrix: NumpyArray, x: NumpyArray, axis: int, *, out: NumpyArray):
        # create a view of both input and output, where the axis over which we don't multiply are
        # squashed to one axis before 'axis', and one axis after 'axis'
        assert matrix.dense
        assert x.dense
        assert out.dense
        assert matrix.shape[1] == x.shape[axis]

        d_in = x.d
        d_shape = np.prod(d_in.shape[:axis]), -1, np.prod(d_in.shape[axis + 1 :])
        d_in = d_in.reshape(d_shape)
        d_out = out.d.reshape(d_shape)
        np.einsum("ba,cad->cbd", matrix.d, d_in, out=d_out)

    def mix(
        self,
        alpha: complex,
        a: Union[NumpyArray, NumpySparse],
        beta: complex,
        b: Union[NumpyArray, NumpySparse],
        out: NumpyArray,
    ):
        """Computes out->α·a + β·b.
        Supports sparse data for a or b, but not for both."""
        assert out.dense
        assert a.shape == b.shape == out.shape

        if a.sparse:
            if b.sparse:
                raise ValueError("Cannot mix two sparse arrays")
            return self.mix(beta, b, alpha, a, out)  # swap a and b

        if b.sparse:
            if not (alpha == 1.0 and a.d is out.d):
                _scale(alpha, a.d, 0.0, out.d)  # α·a->out
            for slices, value in b.sd:
                o = out.d[slices]
                _mix(alpha, o, beta, value, o)
        else:
            _mix(alpha, a.d, beta, b.d, out.d)

    def scale(self, alpha: scalar, a: NumpyArray, *, offset: scalar = 0.0, out: NumpyArray):
        """Computes α·a + offset"""
        assert a.dense
        assert out.dense
        assert a.shape == out.shape

        _scale(alpha, a.d, offset, out.d)

    def inner_product(self, a: NumpyArray, b: NumpyArray) -> complex:
        assert a.dense
        assert b.dense
        assert a.shape == b.shape

        retval = np.vdot(a.d, b.d)
        return retval.real if a is b else retval  # remove small imaginary part if present

    def allocate(self, shape: tuple[int, ...], data: Optional[array_like] = None) -> Array:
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
            if data.shape != shape:
                raise ValueError(f"Expected shape {shape}, got {data.shape}")
            d = np.array(data, dtype=dtype)

        return NumpyArray(self, d)

    def edges(self, x: NumpyArray, widths: Sequence[int]):
        assert x.dense

        def compute_slice(dd) -> tuple[slice, ...]:
            if dd % 2 == 0:
                return (slice(None),) * dd // 2 + (slice(0, widths[dd]),)
            else:
                return (slice(None),) * dd // 2 + (slice(-widths[dd], None),)

        return x.d(*[compute_slice(dd) for dd in range(len(widths))])

    def enclosing_circle(self, x: NumpyArray) -> tuple[complex, float]:
        assert x.dense

        r_min = np.min(x.d.real)
        r_max = np.max(x.d.real)
        i_min = np.min(x.d.imag)
        i_max = np.max(x.d.imag)
        c = (r_min + r_max) / 2 + 1j * (i_min + i_max) / 2
        r = np.max(np.abs(x.d - c))
        return c, r

    def multiply(self, a: NumpyArray, b: NumpyArray, out: NumpyArray):
        assert a.dense
        assert b.dense
        assert out.dense
        assert a.shape == b.shape == out.shape

        np.multiply(a.d, b.d, out=out.d)

    def convolve(self, x: NumpyArray, kernel: NumpyArray, *, out: NumpyArray):
        assert x.dense
        assert kernel.dense
        assert out.dense
        assert x.shape == kernel.shape == out.shape

        if x is not out:
            np.copyto(out.d, x.d)

        fft.fftn(out.d, overwrite_x=True)
        out *= kernel
        fft.ifftn(out.d, overwrite_x=True)

    def deconvolve(self, x: NumpyArray, kernel: NumpyArray, *, out: NumpyArray):
        assert x.dense
        assert kernel.dense
        assert out.dense
        assert x.shape == kernel.shape == out.shape

        if x is not out:
            np.copyto(out.d, x.d)

        fft.fftn(out.d, overwrite_x=True)
        out /= kernel
        fft.ifftn(out.d, overwrite_x=True)

    def sparse(self, data: sparse_data, shape: tuple[int, ...]) -> NumpySparse:
        return NumpySparse(self, data, shape)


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
