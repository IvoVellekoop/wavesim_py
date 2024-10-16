import numpy as np
from itertools import chain
from typing import Union, Sequence, Optional, SupportsIndex
from abc import ABC, abstractmethod

scalar = Union[float, complex]
array_like = Union[np.ndarray, scalar]
shape_type = Sequence[int]  # will be converted to tuple in the constructor


class Array(ABC):
    """Array interface, common for all backends"""

    def __init__(self, pos: shape_type, shape: shape_type, dtype: np.dtype):
        self.pos = tuple(pos)
        self.shape = tuple(shape)
        self.slices = tuple(slice(p, p + s, 1) for p, s in zip(pos, shape))
        self.dtype = dtype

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
                if step is None:
                    step = 1
            else:
                start = s
                stop = s + 1
                step = 1
            new_slices.append(slice(start, stop, step))

        return self._slice(tuple(new_slices))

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
    def _slice(self, slices: tuple[slice, ...]) -> "Array":
        """Returns a slice of the array.

        This function is called by __getitem__ to create a view of the array.
        Positions are *relative* to the start of the array (relative to self.pos)
        The slices are all guaranteed lie inside the array boundaries
        """
        ...

    @abstractmethod
    def gather(self):
        """Return the data as a numpy array"""
        ...

    def matmul(self, matrix: "Array", x: "Array", axis: int):
        """Matrix multiplication with specified matrix along specified axis and returns the result in self
        Args:
            matrix: matrix (N × Μ) to multiply with
            x: input data
            axis: axis along which to multiply. The dimension of this axis must match the number of columns in the matrix (Μ)
         Returns:
            The result of the matrix multiplication, with the specified axis now having size N
        """
        raise NotImplementedError(f"matmul not implemented for {self}")

    def mix(self, alpha: scalar, a: "Array", beta: scalar, b: "Array"):
        """Computes α·a + β·b

        If a, b and self are the array class, this will call _mix.
        Otherwise, this will call _mix_into and add.
        """
        assert a.shape == b.shape == self.shape
        assert a.pos == b.pos == self.pos
        if a.__class__ is b.__class__ is self.__class__:
            self._mix(alpha, a, beta, b)
        else:
            if a._mix_into(alpha, beta, b, out=self):
                return
            if b._mix_into(beta, alpha, a, out=self):
                return
            raise ValueError(f"Mixing not supported between {a.__class__}, {b.__class__}, and {self.__class__}")

    @abstractmethod
    def _mix(self, alpha: scalar, a: "Array", beta: scalar, b: "Array"):
        """Computes α·a + β·b -> self

        a, b and self are guaranteed to have the same array class and the same size and position
        """
        ...

    def _mix_into(self, alpha: scalar, beta: scalar, b: "Array", *, out: "Array") -> bool:
        """Computes α·self + β·b -> out

        This function is called when b or out have different array classes
        Returns:
            True if the operation was performed, False if the data types were not compatible with this operation
        """
        return False

    @abstractmethod
    def inner_product(self, b: "Array") -> complex:
        """Computes the inner product of two arrays (squashed to vectors)

        The multi-dimensional arrays are flattened before computing the inner product..
        The inner product is linear in the argument (b), and conjugate-linear in the first argument (self).
        When a is b, the result is guaranteed to be real.
        """
        ...

    def enclosing_circle(self) -> tuple[complex, float]:
        """Computes a circle enclosing all complex values in the array

        The circle does not need to be the smallest enclosing circle. It just should be large enough to contain all values:

        max |x-c| ≤ r

        Returns:
            (c:complex, r:float) the center and radius of the circle
        """
        raise NotImplementedError(f"allocate not implemented for {self}")

    def multiply(self, a: "Array", b: "Array"):
        """Element-wise multiplication."""
        raise NotImplementedError(f"multiply not implemented for {self}")

    def divide(self, a: "Array", b: "Array"):
        """Element-wise division."""
        raise NotImplementedError(f"divide not implemented for {self}")

    @abstractmethod
    def scale(self, alpha: scalar, a: "Array", *, offset: scalar = 0.0):
        """Computes α·a + offset"""
        ...

    def fft(self, axes: Optional[Sequence[int]] = None):
        """Perform an in-place FFT along the specified axis"""
        raise NotImplementedError(f"fft not implemented for {self}")

    def ifft(self, axes: Optional[Sequence[int]] = None):
        """Perform an in-place inverse FFT along the specified axis"""
        raise NotImplementedError(f"ifft not implemented for {self}")

    def factory(self) -> "Factory":
        """Returns a factory object that can be used to create new arrays with properties equal to the current array."""
        return Factory(self.__class__, pos=self.pos, shape=self.shape, dtype=self.dtype)

    def copy(self) -> "Array":
        """Return a copy of the array
        Note: todo: this default implementaton is inefficient and should be optimized by subclasses.
        """
        return self.factory().new(data=self.gather())


class Factory:
    def __init__(self, constructor: callable, **kwargs):
        self.constructor = constructor
        self.arguments = kwargs

    def new(self, data: Optional[array_like] = None, **kwargs):
        """Return an empty array with the same shape, position, and data type as this array, unless overridden."""
        kwargs = {**self.arguments, **kwargs}  # use defaults for missing arguments
        if not (data is None or np.isscalar(data)):
            kwargs["shape"] = data.shape
        return self.constructor(data, **kwargs)
