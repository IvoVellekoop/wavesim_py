import numpy as np
from itertools import chain
from typing import Union, Sequence, Optional, SupportsIndex
from abc import ABC, abstractmethod

scalar = Union[float, complex]
array_like = Union[np.ndarray, scalar]
shape_type = tuple[int, ...]


class Array(ABC):
    """Array interface, common for all backends"""

    def __init__(self, pos: shape_type, shape: shape_type, engine: "Engine"):
        self.pos = pos
        self.shape = shape
        self.engine = engine
        self.slices = tuple(slice(p, p + s) for p, s in zip(pos, shape))

    @property
    def is_multi(self) -> bool:
        return False

    def __getitem__(self, slices: Union[slice, Sequence[Union[slice, SupportsIndex]]]) -> Optional["Array"]:
        """Return a view of the array with the specified slices.

        Returns None if the slices are located outside of the object.
        Returns a partial view if the slices are partially outside of the object.
        """
        # Check if slices are out of bounds. When completely out of bounds, return None
        # when partially out of bounds, adjust the bounds so that the slice fits
        if not isinstance(slices, tuple):
            slices = (slices,)
        new_slices = []
        for d, s in enumerate(slices):
            if isinstance(s, slice):
                start = max(0, s.start - self.pos[d]) if s.start is not None else 0
                stop = min(self.shape[d], s.stop - self.pos[d]) if s.stop is not None else self.shape[d]
                step = s.step
                if start >= stop:
                    stop = start
            else:
                start = s
                stop = s + 1
                step = None
            new_slices.append(slice(start, stop, step))

        return self._slice(new_slices)

    def __setitem__(self, slices: Sequence[Union[slice, SupportsIndex]], value: Union["Array", array_like]):
        """Set the data of the array with the specified slices.

        The value can be a scalar, a numpy array, or another Array object.
        """
        s = self[slices]
        s.set(value)

    def set(self, src: Union["Array", array_like]):
        """Copy the data from src to this array"""
        raise NotImplementedError(f"copy_from not implemented for {self}")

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

    def copy(self, src: Array, *, out: Array):
        """Copy the data from src to out"""
        raise NotImplementedError(f"copy not implemented for {self}")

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
        self, data: Optional[array_like], shape: Optional[shape_type], pos: Optional[shape_type] = None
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
