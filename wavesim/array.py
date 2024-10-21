from numbers import Number

import numpy as np
from typing import Union, Sequence, Optional, SupportsIndex, Callable, Iterable
from abc import ABC, abstractmethod

from numpy._typing import NDArray

from wavesim.dispatcher import Dispatcher, dispatch

# Define type aliases for better readability
scalar = Number
array_like = Union[np.ndarray, scalar]
shape_type = Sequence[int]
slice_entry = Union[slice, SupportsIndex]


class ax_:
    """A placeholder for the axis argument in functions that operate along an axis.

    This object can be used in [] indexing to specify the axis along which an operation should be performed.
    For example:

        a[ax_[3], 5:6]

    is equivalent to:

        a[:, :, :, 5:6, ...]
    """

    def __init__(self, axis: Union[int, Iterable[int]]):
        self.axis = tuple(axis) if isinstance(axis, Iterable) else (axis,)

    def generate(self, slices, ndim: int):
        all_slices = [slice(None) for _ in range(ndim)]
        for i, a in enumerate(self.axis):
            all_slices[a] = slices[i]
        return tuple(all_slices)


class Array(ABC):
    """Array interface, common for all backends

    A backend should register the following functions using the @dispatch decorator:
    - mix(alpha: scalar, a: Array, beta: scalar, b: Array, out: Array)
    - multiply(a: Array, b: Array, out: Array, mapping:tuple)
    - divide(a: Array, b: Array, out: Array)
    - scale(alpha: scalar, a: Array, offset: scalar, out: Array)
    - inner_product(a: Array, b: Array) -> complex
    - set(a: Array, value: array_like)
    - set(a: Array, value: scalar)

    Where one or more of the Array classes is replaced by the specific backend class.
    """

    # Declare dispatchers for the different functions
    # Some functions have a symmetry that allows them to be called with the arguments swapped
    # For these functions, we specify a list of permuted arguments that should be tried as well.
    mix = Dispatcher("mix", symmetry=((2, 3, 0, 1, 4),))  # (α: scalar, a: Array, β: scalar, b: Array, out: Array):
    multiply = Dispatcher("multiply", symmetry=((1, 0, 2),))  # (a: Array, b: Array, out: Array):
    divide = Dispatcher("divide")  # def _divide(a: Array, b: Array, out: Array):
    matmul = Dispatcher("matmul")  # (matrix: Array, x: Array, axis: int, out: Array):
    scale = Dispatcher("scale")  # (alpha: scalar, a: Array, offset: scalar, out: Array):
    inner_product = Dispatcher("inner_product", symmetry=((1, 0),))  # (a: NumpyArray, b: NumpyArray) -> complex:
    set = Dispatcher("set")

    def __init__(self, /, *, pos: Optional[shape_type], shape: shape_type, dtype: np.dtype):
        if pos is None:
            pos = (0,) * len(shape)
        elif len(pos) != len(shape):
            raise ValueError("Position and shape must have the same number of dimensions")
        self.pos = tuple(pos)
        self.shape = tuple(shape)
        self.slices = box(start=pos, stop=np.add(pos, shape))
        self.dtype = dtype
        self.end_pos = np.add(self.pos, self.shape)  # this is used a lot so we cache it

    def __getitem__(self, slices: Union[slice, Sequence[Union[ax_, slice, SupportsIndex]]]) -> "Array":
        """Return a view of the array with the specified slices.

        Args:
            slices: tuple of slices for each dimension. These slices are in *absolute* positions.
                For example, a value of 0 will lie outside of the array if the array has a pos > 0.
                Negative numbers are counted from the end of the array, which is located at pos+shape.
                starting points of None are treated as pos, and end points of None are treated as pos+shape.
                If part of the slice is out of bounds of the array, the slice is adjusted so that it fits. This means that the size of the returned array
                need not match the slice length and may even be zero.

        Raises:
            IndexError: if the slice is out of bounds
        """
        start, stop = slices_to_pos(slices, self.pos, self.end_pos)
        if any(np.less(start, self.pos)) or any(np.greater(stop, self.end_pos)) or any(np.less(stop, start)):
            raise IndexError(f"Invalid slice {slices} for array with shape {self.shape} and position {self.pos}")
        relative_slices = pos_to_slices(start - self.pos, stop - self.pos)
        return self._slice(relative_slices)

    def intersect(self, slices: Union[slice, Sequence[Union[ax_, slice, SupportsIndex]]]) -> Optional["Array"]:
        """Returns the part of the array that is inside the slices, or None if the slices are completely out of bounds."""
        start, stop = slices_to_pos(slices, self.pos, self.end_pos)
        start = np.clip(start, self.pos, self.end_pos)
        stop = np.clip(stop, self.pos, self.end_pos)
        if any(np.less_equal(stop, start)):
            return None
        relative_slices = pos_to_slices(start - self.pos, stop - self.pos)
        return self._slice(relative_slices)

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
        set(self, value)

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
        raise NotImplementedError(f"enclosing_circle not implemented for {self}")

    def fft(self, axes: Optional[Sequence[int]] = None):
        """Perform an in-place FFT along the specified axis"""
        raise NotImplementedError(f"fft not implemented for {self}")

    def ifft(self, axes: Optional[Sequence[int]] = None):
        """Perform an in-place inverse FFT along the specified axis"""
        raise NotImplementedError(f"ifft not implemented for {self}")

    @abstractmethod
    def move(self, by: shape_type) -> "Array":
        """Return a view of the data with the position and shape adjusted by the specified amount"""
        ...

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


@dispatch
def set(a: Array, value: Array):
    """Copies data from one array to the other, using a numpy array as intermediate."""
    assert a.shape == value.shape
    assert a.pos == value.pos
    set(a, value.gather())


def box(*, start: shape_type, stop: shape_type) -> tuple[slice, ...]:
    """Create a tuple of slices that selects a block of an array.

    Args:
        start: The start position of the block.
        stop: The end position of the block.
    """
    return tuple(slice(f, l) for f, l in zip(start, stop))


def _relative_index(index, pos, end_pos) -> int:
    """Converts Return the start index of a slice, or 0 if the slice is None"""
    if index < 0:
        index += end_pos
    if index < pos or index > end_pos:
        raise IndexError(f"Index {index} is out of bounds [{pos}, {end_pos}]")
    return index - pos


def slices_to_pos(
    slices: Union[slice_entry, Iterable[Union[slice_entry, ax_]]], start_pos: shape_type, end_pos: shape_type
) -> tuple[NDArray[int], NDArray[int]]:
    """Convert a tuple of slices to start and end position

    This function processes integer indices, slices with positive, negative and None entries, and ax_ objects.
    """
    ndim = len(start_pos)
    if not isinstance(slices, tuple):
        # convert single slice or index to tuple
        slices = (slices,)
    elif isinstance(slices[0], ax_):
        # if first entry is an ax_ object, generate full slices
        slices = slices[0].generate(slices[1:], ndim)

    slice_start = np.array(start_pos)
    slice_stop = np.array(end_pos)
    for d, s in enumerate(slices):
        if isinstance(s, slice):
            if s.step is not None and s.step != 1:
                raise NotImplementedError("Slices with step != 1 are not supported")
            slice_start[d] = _process_index(s.start, end_pos=end_pos[d], default=start_pos[d])
            slice_stop[d] = _process_index(s.stop, end_pos=end_pos[d], default=end_pos[d])
        else:
            slice_start[d] = _process_index(s, end_pos=end_pos[d], default=0)
            slice_stop[d] = slice_start[d] + 1

    return slice_start, slice_stop


def _process_index(index: Optional[int], end_pos: int, default: int):
    if index is None:
        return default
    if index < 0:
        return index + end_pos
    return index


def pos_to_slices(start_pos: shape_type, end_pos: shape_type) -> tuple[slice, ...]:
    """Convert start and end position to slices"""
    return tuple(slice(s, e) for s, e in zip(start_pos, end_pos))
