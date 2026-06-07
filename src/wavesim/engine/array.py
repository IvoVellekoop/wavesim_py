import math
from abc import ABC, abstractmethod
from typing import Sequence, Iterable

import numpy as np

from .dispatcher import dispatch
from .index_utils import slices_to_pos, shape_like, indexing_type
from copy import copy as object_copy

# Define type aliases for better readability
scalar = complex | float
array_like = np.ndarray | scalar


class Array(ABC):
    """Array interface, common for all backends

    Where one or more of the Array classes is replaced by the specific backend class.
    """

    def __init__(self, /, *, shape: shape_like, dtype: np.dtype, **kwargs):
        if dtype not in (np.float16, np.float32, np.float64, np.complex64, np.complex128):
            raise ValueError(f"Unsupported data type {dtype}")
        self.dtype = dtype
        self.shape = tuple(shape)
        self._kwargs = kwargs

    def __repr__(self):
        return f"{self.__class__.__name__}(shape={self.shape}, dtype=<{self.dtype}>)"

    def __getitem__(self, slices: indexing_type) -> "Array":
        """Return a view of the array with the specified slices.

        Args:
            slices: tuple of slices or indices for each dimension.
                Negative numbers are counted from the end of the array.
                If an integer is used for indexing, the indexed dimension is removed from the shape (as in numpy).
                Alternatively, an ax_ object may be used for indexing.

        Raises:
            IndexError: if the slice is out of bounds
        """
        return self._slice(*slices_to_pos(slices, self.shape))

    def slice(self, start: Iterable[int], stop: Iterable[int]) -> "Array":
        """Return a view of the array with the specified slices.

        The specified start and stop point must lie within the array boundaries,
        except for broadcast axes, for which the start and stop points are ignored
        and an axis of size 1 is returned.

        Args:
            start: start position for each axis
            stop: stop position for each axis
                The slices are all guaranteed lie inside the array boundaries:
                0 ≤ start ≤ stop ≤ shape
        """
        start = np.fromiter((start_ if sz != 1 else 0 for start_, sz in zip(start, self.shape)), dtype=int)
        stop = np.fromiter((stop_ if sz != 1 else 1 for stop_, sz in zip(stop, self.shape)), dtype=int)
        return self._slice(start, stop)

    def __setitem__(self, slices: indexing_type, value):
        """Set the data of the array with the specified slices.

        The value can be a scalar, a numpy array, or another Array object, or anything else that the backend supports.
        """
        s = self[slices]
        s.copy_from(value)

    @property
    def ndim(self):
        """Number of dimensions"""
        return len(self.shape)

    @property
    def size(self):
        """Total number of elements"""
        return math.prod(self.shape)

    def norm_squared(self) -> float:
        """Returns the squared norm of the array, defined as the sum of the squared absolute values of the elements."""
        return float(self.inner_product(self).real)  # remove small imaginary part if present

    @abstractmethod
    def inner_product(self, other: "Array") -> complex:
        """Returns the inner product of this array with another array, defined as the sum of the products of the elements."""
        ...

    @abstractmethod
    def _slice(self, start: np.ndarray, stop: np.ndarray) -> "Array":
        """Returns a slice of the array.

        Args:
            start: start position for each axis
            stop: stop position for each axis
                The slices are all guaranteed lie inside the array boundaries:
                0 ≤ start ≤ stop ≤ shape
        """
        ...

    @abstractmethod
    def copy_from(self, source):
        """Copy the data from another source

        It is up to the implementation to decide if the type and format of the source are acceptable, and to perform any necessary conversions.
        Args:
            source: the data to copy from. This may be a scalar, a numpy array, or another Array object, or anything else that the backend supports.
        """
        ...

    @abstractmethod
    def gather(self) -> np.ndarray:
        """Return the data as a numpy array"""
        ...

    @property
    @abstractmethod
    def is_full(self):
        """Returns True if the array is fully populated with data

        True means that the array can be overwritten with full data. For sparse or constant arrays return False.
        """
        ...

    def enclosing_circle(self, enforce_gain_free=False) -> tuple[complex, float]:
        """Computes a circle enclosing all complex values in the array

        The circle does not need to be the smallest enclosing circle.
        It just should be large enough to contain all values:

        max ``|x-c|`` ≤ r

        Arguments:
            enforce_gain_free: When True, this check if the real part of the array elements is non-negative.
                If not, raises an error.

        Returns:
            (c:complex, r:float) the center and radius of the circle
        """
        raise NotImplementedError(f"enclosing_circle not implemented for {self}")

    @abstractmethod
    def transpose(
        self, axes: int | Sequence[int | None], *, to: int | Sequence[int] | None = None, ndim: int | None = None
    ) -> "Array":
        """Returns a view of the data with the axes transposed

        Args:
            axes: selection of the axes from the source (self). When an integer, this is equivalent to (axes,).
                Each of the old axes must be present exactly once, except for axes of size 1, which can be removed
                The axes sequence can include 'np.newaxis' entries to indicate newly added broadcast axes (of size 1).
            to: the new axes of the target array. When absent, this is equivalent to 0, 1, 2, 3, ndim-1
            ndim: the total number of axes in the target array.
                The 'to' array is extended with _leading_ broadcast axes (size 1) if necessary.
                When absent, equals the number of elements in ``axes`` or the maximum value in ``to`` + 1,
                whichever is higher

        Example:
                # transpose a 1-D array to an array with shape (∞, ∞, N, ∞) in three equivalent ways
                xb1 = x.transpose((np.newaxis, np.newaxis, 0, np.newaxis))
                xb2 = x.transpose(0, to=2, ndim=4)
                xb3 = x.transpose((0, np.newaxis), to=(2,3))
        """
        ...

    def _parse_transpose(
        self, axes: int | Sequence[int | None], to: int | Sequence[int] | None = None, ndim: int | None = None
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        """Helper function to parse the arguments of the transpose function.

        Returns:
            tuple of:
                from_axes: list of axes to select from the source array in order
                new_axes: positions where to insert new broadcast axes (compatible with np.expand_dims).
                    These are the positions in the array _after_ inserting the new axes, so it is not
                    compatible with ``np.insert``
                all_axes: same list as ``from_axis``, interleaved with ``np.newaxis`` at the new axes
        """
        # 'axes' contains a list of all axes in the source array
        # 'ndim' of the output array can be specified, or is inferred from the axes and 'to' arguments
        if not isinstance(axes, Sequence):
            axes = (axes,)
        ndim = ndim if ndim is not None else (np.max(to) + 1 if to is not None else len(axes))
        if ndim < self.ndim:
            raise ValueError("ndim cannot be lower than the dimensionality of the source array (length of 'axes')")

        # now place each of the axes in the correct order, and add broadcast axes if needed
        full_from = np.full(ndim, np.newaxis)
        if to is not None:
            to = np.atleast_1d(np.asarray(to))
            full_from[to] = axes
        else:
            full_from[-len(axes) :] = axes

        from_axes = tuple(a for a in full_from if a is not None)
        new_axes = tuple(i for i, a in enumerate(full_from) if a is None)
        shape = tuple(self.shape[a] if a is not None else 1 for a in full_from)
        return tuple(from_axes), tuple(new_axes), shape


class Backend(ABC):
    """Backend for computations.
    Available backends:
    - numpy: single and double precision.
    - cupy: single and double precision. Each Backend is associated with a specific GPU device.
    """

    @abstractmethod
    def allocate(
        self, data: array_like | None, shape: shape_like | None = None, is_complex: bool = False, copy: bool = True
    ) -> Array:
        """Allocate a new data array and initialize it with 'data'

        Args:
            shape: shape of the array to allocate.
            data: data to initialize the array with.
                This may be a scalar, a numpy array, or another Array object, or anything else that the backend supports.
                When 'None' is passed, the array is not initialized.
            complex: whether to create a complex array.
            kwargs: optional parameters to change in the new array, such as shape (todo: or labels)
        """
        ...


# region Functions that have a default implementation in terms of other functions
@dispatch
def lerp(a: Array | scalar, b: Array | scalar, weight: scalar, /, *, out: Array):
    """Computes out = (1-weight)·a + weight·b = a + weight · (b-a)

    Default implementation in case weight is a scalar.
    """
    mix(1.0 - weight, a, weight, b, out=out)


@dispatch
def add(a: Array | scalar, b: Array | scalar, /, *, out: Array):
    """Computes a + b

    This is a convenience function for mix(1.0, a, 1.0, b, out=out)
    """
    # mix(1.0, a, 1.0, b, out=out)
    raise NotImplementedError(f"add not implemented for arrays of type ({type(a)}, {type(b)})->{type(out)}")


@dispatch
def subtract(a: Array | scalar, b: Array | scalar, /, *, out: Array):
    """Computes a - b

    This is a convenience function for mix(1.0, a, -1.0, b, out=out)
    """
    # mix(1.0, a, -1.0, b, out=out)
    raise NotImplementedError(f"add not implemented for arrays of type ({type(a)}, {type(b)})->{type(out)}")


def scale(alpha: scalar, a: Array | scalar, /, *, offset: Array | scalar = 0.0, out: Array):
    """Computes out = α·a + offset

    This is a convenience function for mix(alpha, a, 0.0, offset, out=out)
    """
    mix(alpha, a, 1.0, offset, out=out)


# region Functions that should be implemented by the backend


@dispatch
def mix(alpha: scalar, a: Array | scalar, beta: scalar, b: Array | scalar, /, *, out: Array):  # noqa unused arguments
    """Computes out = α·a + β·b"""
    raise NotImplementedError(f"mix not implemented for arrays of type {type(a)}, {type(b)}, {type(out)}")


@dispatch
def lerp(
    a: Array | scalar,
    b: Array | scalar,
    weight: Array | scalar,
    /,
    *,
    out: Array,
):
    """Computes out = (1-weight)·a + weight·b = a + weight · (b-a)"""
    raise NotImplementedError(
        f"lerp not implemented for arrays of type ({type(a)}, {type(b)}, {type(weight)})->{type(out)}"
    )


@dispatch
def multiply(a: Array | scalar, b: Array | scalar, /, *, out: Array):
    """Computes out = a*b"""
    raise NotImplementedError(f"multiply not implemented for arrays of type ({type(a)}, {type(b)})->{type(out)}")


@dispatch
def divide(a: Array | scalar, b: Array | scalar, /, *, out: Array):
    """Computes out = a/b"""
    raise NotImplementedError(f"divide not implemented for arrays of type ({type(a)}, {type(b)}), {type(out)}")


@dispatch
def matmul(matrix: Array, x: Array, /, *, axis: int, out: Array):  # noqa unused arguments
    raise NotImplementedError(f"matmul not implemented for arrays of type ({type(matrix)}, {type(x)})->{type(out)}")


@dispatch
def fft(x: Array, /, *, axes: tuple[int, ...], out: Array):  # noqa unused arguments
    """Perform an FFT along the specified axis"""
    raise NotImplementedError(f"fft not implemented for {type(x)}->{type(out)}")


@dispatch
def ifft(x: Array, /, *, axes: tuple[int, ...], out: Array):  # noqa unused arguments
    """Perform an inverse FFT along the specified axis"""
    raise NotImplementedError(f"ifft not implemented for {type(x)}->{type(out)}")


@dispatch
def ifft_normalization(x: Array, norm: str, /, *, axes: tuple[int, ...], out: Array):  # noqa unused arguments
    """Perform an in-place inverse FFT along the specified axis"""
    raise NotImplementedError(f"ifft_normalization not implemented for {type(x)}->{type(out)}")


# endregion
