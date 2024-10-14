from abc import ABC, abstractmethod
from itertools import chain
from typing import Optional, Union, Sequence
import numpy as np
from .base import scalar, array_like


class Array(ABC):
    """Array interface, common for all backends"""

    def __init__(self, pos: tuple[int, ...], shape: tuple[int, ...], engine: "Engine"):
        self.pos = pos
        self.shape = shape
        self.engine = engine
        self.slices = tuple(slice(p, p + s) for p, s in zip(pos, shape))

    def __getitem__(self, slices: Sequence[slice]) -> Optional["Array"]:
        """Return a view of the array with the specified slices.

        Returns None if the slices are located outside of the object.
        Returns a partial view if the slices are partially outside of the object.
        """
        # Check if slices are out of bounds. When completely out of bounds, return None
        # when partially out of bounds, adjust the bounds so that the slice fits
        new_slices = []
        for d, s in enumerate(slices):
            start = max(0, s.start - self.pos[d])
            stop = min(self.shape[d], s.stop - self.pos[d])
            if start >= stop:
                return None
            new_slices.append(slice(start, stop))

        return self._slice(new_slices)

    @property
    def ndim(self):
        """Number of dimensions"""
        return len(self.shape)

    def split(self, axis: int, positions: Sequence[int]) -> tuple[Optional["Array"], ...]:
        """Split the array along the specified axis

        This function returns (writable) views of the data. The original data is not copied.

        Args:
            axis: axis along which to split
            positions: positions at which to split. This is the absolute position (not relative to self.pos)
        Returns:
            tuple of the parts before, between and after the split positions. If any parts is empty, it is None.
        """
        parts = []
        start = self.pos[axis]
        base_slices = (slice(None),) * axis
        for end in chain(positions, self.pos[axis] + self.shape[axis]):
            slices = base_slices + (slice(start, end),)
            parts.append(self[slices])
            start = end

        return tuple(parts)

    @abstractmethod
    def _slice(self, slices: Sequence[slice]) -> "Array":
        """Returns a slice of the array.

        This function is called by __getitem__ to create a view of the array.
        Positions are *relative* to the start of the array (relative to self.pos)
        The slices are all guaranteed lie inside the array boundaries and have a step of 1.
        """
        ...

    @abstractmethod
    def gather(self):
        """Return the data as a numpy array"""
        ...


class MultiArray(Array):
    """An array consisting of multiple sub-arrays.

    Used for domain decomposition and sparse arrays.
    """

    def gather(self):
        total = numpyengine.NumpyArray(np.zeros(self.shape, dtype=np.complex64), self.pos)
        add(total, self, out=total)  # mix in
        return total.gather()

    def __init__(self, subarrays: Sequence[Array], pos=None, shape=None):
        self.subarrays = subarrays
        if len(subarrays) == 0:
            zeros = (0,) * len(pos)
            super().__init__(zeros, zeros, _multiengine)
            return

        ndim = subarrays[0].ndim
        if pos is None:
            pos = tuple([min(sub.pos[d] for sub in subarrays) for d in range(ndim)])
        if shape is None:
            shape = tuple([max(sub.pos[d] + sub.shape[d] for sub in subarrays) - pos[d] for d in range(ndim)])

        super().__init__(pos, shape, _multiengine)

    def __iter__(self):
        return iter(self.subarrays)

    def _slice(self, slices: Sequence[slice]) -> "Array":
        # add the position to the slices
        slices = [slice(p + s.start, p + s.stop) for p, s in zip(self.pos[: len(slices)], slices)]

        # slice each of the subarrays. This automatically adjust bounds and returns None if the slice is out of bounds
        parts = [sub[slices] for sub in self.subarrays]

        # remove None parts
        parts = [p for p in parts if p is not None]

        if len(parts) == 1:
            return parts[0]

        return MultiArray(parts)  # 0, 2 or more parts


class Engine(ABC):
    """Engine interface, common for all backends

    The engine is responsible for performing the actual computations on the data.
    There are different engines for different backends (numpy, pytorch, etc.)
    The engine supports  low-level operations, such as matrix multiplication, addition, etc.
    It does not 'know' anything about the specific system that is solved, or about domain decomposition,
    or the type of algorithm that is used.

    Some compound operations are provided. These have a default implementation in the Engine base class.
    For performance, a subclass of Engine can override these compound operations with a more efficient implementation.

    The engine is not accessed in user code directly. Instead, the functions mix, add, subtract, convolve, etc. are used.
    These functions also provide type and size checking. These checks do not need to be done in the engine itself..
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

    def convolve(self, x: Array, kernel: Array, *, out: Array):
        """Computes the convolution x * y through a fast convolution.

        out = F⁻¹(F(x) · F(y))
        """
        raise NotImplementedError(f"convolve not implemented for {self}")

    def deconvolve(self, x: Array, kernel: Array, *, out: Array):
        """Computes the deconvolution of x by y through a fast convolution

        out = F⁻¹(F(x) / F(y))
        """
        raise NotImplementedError(f"deconvolve not implemented for {self}")

    def allocate(
        self, data: Optional[array_like], shape: Optional[tuple[int, ...]], pos: Optional[tuple[int, ...]] = None
    ) -> Array:
        """Allocates new memory and optionally fill it with data from a numpy array or scalar

        Args:
            shape: shape of the array
            data: data to fill the array with. If None, the array is uninitialized. If a scalar, the array is filled with this scalar
            pos: position of the array, defaults to (0,0,...)
        """
        raise NotImplementedError(f"allocate not implemented for {self}")

    def enclosing_circle(self, x: Array) -> tuple[complex, float]:
        """Computes a circle enclosing all complex values in the array

        The circle does not need to be the smallest enclosing circle. It just should be large enough to contain all values:

        max |x-c| ≤ r

        Returns:
            (c:complex, r:float) the center and radius of the circle
        """
        raise NotImplementedError(f"allocate not implemented for {self}")

    def scale(self, alpha: scalar, a: Array, *, offset: scalar = 0.0, out: Array):
        """Computes α·a + offset"""
        ...

    @abstractmethod
    def multiply(self, a: Array, b: Array, out: Array):
        """Element-wise multiplication."""
        ...


def matmul(matrix: Array, x: Array, axis: int, *, out: Array):
    """Matrix multiplication with specified matrix along specified axis
    Args:
        matrix: matrix (N × Μ) to multiply with
        x: input data
        axis: axis along which to multiply. The dimension of this axis must match the number of columns in the matrix (Μ)
        out: output array. The shape of this array must match the input array, except for the specified axis, which will have size N
    Returns:
        The result of the matrix multiplication, with the specified axis now having size N
    """
    assert matrix.engine == x.engine == out.engine
    assert matrix.shape[1] == x.shape[axis]
    assert out.shape == x.shape[:axis] + (matrix.shape[0],) + x.shape[axis + 1 :]

    out.engine.matmul(matrix, x, axis, out=out)


def mix(alpha: scalar, a: Array, beta: scalar, b: Array, *, out: Array):
    """Computes α·a + β·b
    This is the only function that can combine sparse and non-sparse data.
    """
    if isinstance(a, MultiArray):
        if isinstance(b, MultiArray):
            raise ValueError("Cannot mix two sparse arrays")
        return mix(beta, b, alpha, a, out=out)  # swap a and b

    if isinstance(b, MultiArray):
        if not (alpha == 1.0 and a is out):
            scale(alpha, a, out=out)  # α·a->out
        for subarray in b:
            o = out[subarray.slices]
            o.engine.mix(alpha, o, beta, subarray, out=o)

    assert a.pos == b.pos == out.pos
    assert a.shape == b.shape == out.shape
    assert a.engine is b.engine is out.engine

    out.engine.mix(alpha, a, beta, b, out=out)


def inner_product(a: Array, b: Array) -> complex:
    """Computes the inner product of two arrays (squashed to vectors)

    The multi-dimensional arrays are flattened before computing the inner product..
    The inner product is linear in the second argument (b), and conjugate-linear in the first argument (a).
    When a is b, the result is guaranteed to be real.
    """
    assert a.pos == b.pos
    assert a.shape == b.shape
    assert a.engine is b.engine

    return a.engine.inner_product(a, b)


def add(a: Array, b: Array, *, out: Array):
    """Computes a + b"""
    # default implementation
    mix(1.0, a, 1.0, b, out=out)


def subtract(a: Array, b: Array, *, out: Array):
    """Computes a - b"""
    # default implementation
    mix(1.0, a, -1.0, b, out=out)


def convolve(x: Array, kernel: Array, *, out: Array):
    """Computes the convolution x * y through a fast convolution.

    out = F⁻¹(F(x) · F(y))
    """
    assert x.pos == kernel.pos == out.pos
    assert x.shape == kernel.shape == out.shape
    assert x.engine is kernel.engine is out.engine

    out.engine.convolve(x, kernel, out=out)


def deconvolve(self, x: Array, kernel: Array, *, out: Array):
    """Computes the deconvolution of x by y through a fast convolution

    out = F⁻¹(F(x) / F(y))
    """
    assert x.pos == kernel.pos == out.pos
    assert x.shape == kernel.shape == out.shape
    assert x.engine is kernel.engine is out.engine

    out.engine.deconvolve(x, kernel, out=out)


@abstractmethod
def enclosing_circle(self, x: Array) -> tuple[complex, float]:
    """Computes a circle enclosing all complex values in the array

    The circle does not need to be the smallest enclosing circle. It just should be large enough to contain all values:

    max |x-c| ≤ r

    Returns:
        (c:complex, r:float) the center and radius of the circle
    """
    return x.engine.enclosing_circle(x)


def scale(alpha: scalar, a: Array, *, offset: scalar = 0.0, out: Array):
    """Computes α·a + offset"""
    assert a.pos == out.pos
    assert a.shape == out.shape
    assert a.engine is out.engine

    out.engine.scale(alpha, a, offset=offset, out=out)


def multiply(a: Array, b: Array, out: Array):
    """Element-wise multiplication."""
    assert a.pos == b.pos == out.pos
    assert a.shape == b.shape == out.shape
    assert a.engine is b.engine is out.engine

    out.engine.multiply(a, b, out=out)


class _MultiEngine(Engine):
    """Engine for MultiArray objects

    For all operations, all inputs and outputs must be MultiArray objects, with
    the same number of sub-arrays.
    Each corresponding sub-array in inputs and outputs must have the same position, shape, and engine.
    These parameters may vary between sub-arrays.

    Note:
        The only operation that combines MultiArrays with other arrays is the mix operation.
    """

    def matmul(self, matrix: MultiArray, x: MultiArray, axis: int, *, out: MultiArray):
        for submatrix, subx, subout in zip(matrix, x, out):
            submatrix.engine.matmul(submatrix, subx, axis, out=subout)

    def mix(self, alpha: scalar, a: MultiArray, beta: scalar, b: MultiArray, *, out: MultiArray):
        for suba, subb, subout in zip(a, b, out):
            suba.engine.mix(alpha, suba, beta, subb, out=subout)

    def inner_product(self, a: MultiArray, b: MultiArray) -> complex:
        return sum(suba.engine.inner_product(suba, subb) for suba, subb in zip(a, b))

    def scale(self, alpha: scalar, a: MultiArray, *, offset: scalar = 0.0, out: MultiArray):
        for suba, subout in zip(a, out):
            suba.engine.scale(alpha, suba, offset=offset, out=subout)

    def multiply(self, a: MultiArray, b: MultiArray, out: MultiArray):
        for suba, subb, subout in zip(a, b, out):
            suba.engine.multiply(suba, subb, out=subout)


_multiengine = _MultiEngine()  # singleton instance of the MultiEngine
