from numbers import Number

import numpy as np
from typing import Union, Sequence, Optional, SupportsIndex
from abc import ABC, abstractmethod

from multipledispatch import dispatch


scalar = Number
array_like = Union[np.ndarray, scalar]
shape_type = Sequence[int]  # will be converted to tuple in the constructor


class Array(ABC):
    """Array interface, common for all backends"""

    def __init__(self, /, *, pos: Optional[shape_type], shape: shape_type, dtype: np.dtype):
        if pos is None:
            pos = (0,) * len(shape)
        elif len(pos) != len(shape):
            raise ValueError("Position and shape must have the same number of dimensions")
        self.pos = tuple(pos)
        self.shape = tuple(shape)
        self.slices = tuple(slice(p, p + s, 1) for p, s in zip(pos, shape))
        self.dtype = dtype

    def __getitem__(self, slices: Union[slice, Sequence[Union[slice, SupportsIndex]]]) -> Optional["Array"]:
        """Return a view of the array with the specified slices.

        Returns a partial view if the slices are partially outside of the object.
        Returns None if the slices are completely located outside of the object.
        Args:
            slices: tuple of slices for each dimension. These slices are in *absolute* positions. For example, a value of 0 will lie outside of the array if it has a pos > 0.
                negative numbers are counted from the end of the array, which is located at pos+shape.
                starting points of None are treated as 0, and end points of None are treated as pos+shape.
                If part of the slice is out of bounds of the array, the slice is adjusted so that it fits. This means that the size of the returned array
                need not match the slice length and may even be zero.
        """
        # Check if slices are out of bounds. When completely out of bounds, return None
        # when partially out of bounds, adjust the bounds so that the slice fits
        if not isinstance(slices, tuple):
            slices = (slices,)
        new_slices = []
        for d, s in enumerate(slices):
            if isinstance(s, slice):
                start, stop, step = s.indices(self.pos[d] + self.shape[d])  # interpret slice
                if step is not None and step != 1:
                    raise NotImplementedError("Slices with step != 1 are not supported")
            else:
                assert isinstance(s, SupportsIndex)
                start = s
                stop = s + 1

            # convert to relative position
            start = max(0, start - self.pos[d])
            stop = min(self.shape[d], stop - self.pos[d])
            if start > stop:
                return None  # completely out of bounds
            new_slices.append(slice(start, stop, 1))

        # add : slices for the remaining dimensions
        new_slices.extend(self.slices[len(new_slices) :])
        retval = self._slice(tuple(new_slices))
        if retval is None or retval.size == 0:
            return None
        return retval

    def __setitem__(self, slices: Sequence[Union[slice, SupportsIndex]], value: Union["Array", array_like]):
        """Set the data of the array with the specified slices.

        The value can be a scalar, a numpy array, or another Array object.
        """
        s = self[slices]
        s.set(value)

    def set(self, value):
        """Copy data into this array

        The data source may have any type that is supported by the specific array backend (see _set).
        Implementations should at least supports values of type np.ndarray.
        Array types are automatically converted to np.ndarray data through gather if no optimized version _set is available.
        """
        _set(self, value)

    @property
    def ndim(self):
        """Number of dimensions"""
        return len(self.shape)

    @property
    def size(self):
        """Total number of elements"""
        return np.prod(self.shape)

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

    def enclosing_circle(self) -> tuple[complex, float]:
        """Computes a circle enclosing all complex values in the array

        The circle does not need to be the smallest enclosing circle. It just should be large enough to contain all values:

        max |x-c| ≤ r

        Returns:
            (c:complex, r:float) the center and radius of the circle
        """
        raise NotImplementedError(f"allocate not implemented for {self}")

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
        if data is not None and not np.isscalar(data):
            kwargs["shape"] = data.shape
            if len(kwargs["pos"]) != data.ndim:
                kwargs["pos"] = (0,) * data.ndim
        return self.constructor(data, **kwargs)


@dispatch(Array, Array, Array)
def _divide(a: Array, b: Array, out: Array):
    raise NotImplementedError(f"{a} / {b} -> {out}")


@dispatch(scalar, Array, scalar, Array, Array)
def _mix(alpha: scalar, a: Array, beta: scalar, b: Array, out: Array):
    """Computes out->α·a + β·b."""
    raise NotImplementedError(f"α·{a} + β·{b} -> {out}")


@dispatch(Array, Array, Array)
def _multiply(a: Array, b: Array, out: Array):
    raise NotImplementedError(f"{a} * {b} -> {out}")


@dispatch(Array, Array, scalar, Array)
def _matmul(matrix: Array, x: Array, axis: int, out: Array):
    raise NotImplementedError(f"{matrix} @ {x} -> {out}")


@dispatch(scalar, Array, scalar, Array)
def _scale(alpha: scalar, a: Array, offset: scalar, out: Array):
    """Computes α·a + offset"""
    raise NotImplementedError(f"α·{a} + β -> {out}")


@dispatch(Array, Array)
def _inner_product(a: Array, b: Array) -> complex:
    raise NotImplementedError(f"<{a} · {b}>")


@dispatch(Array, Array)
def _set(a: Array, value: Array):
    """Copies data from one array to the other, using a numpy array as intermediate."""
    assert a.shape == value.shape
    assert a.pos == value.pos
    _set(a, value.gather())
