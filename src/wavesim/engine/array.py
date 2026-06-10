from abc import ABC, abstractmethod
from typing import Sequence, SupportsIndex, overload

import numpy as np
from numpy.typing import NDArray

from .index_utils import shape_like, indexing_type

# Define type aliases for better readability
scalar = np.number | int | float | complex


class Array(ABC):
    """Array interface, common for all backends

    Where one or more of the Array classes is replaced by the specific backend class.
    """

    def __init__(self, /, *, shape: shape_like, dtype: np.dtype):
        self.dtype = np.dtype(dtype)
        self.shape = tuple(shape)
        self.is_complex = np.issubdtype(dtype, np.complexfloating)

    def __repr__(self):
        return f"{self.__class__.__name__}(shape={self.shape}, dtype=<{self.dtype}>)"

    @overload
    def __getitem__(self, key: SupportsIndex | tuple[SupportsIndex, ...]) -> scalar: ...

    @overload
    def __getitem__(
        self,
        key: slice | SupportsIndex | tuple[slice | SupportsIndex, ...],
    ) -> "Array": ...

    def __getitem__(self, key) -> "Array | scalar":
        """Return a view of the array with the specified slices.

        Args:
            numpy-style indexing expression, which can be a single integer or slice, a tuple of integer/slice objects

        Raises:
            IndexError: if the slice is out of bounds
        """
        raise NotImplementedError(f"__getitem__ not implemented for {type(self)}")

    # def slice(self, start: Iterable[int], stop: Iterable[int]) -> "Array":
    #     """Return a view of the array with the specified slices.

    #     The specified start and stop point must lie within the array boundaries,
    #     except for broadcast axes, for which the start and stop points are ignored
    #     and an axis of size 1 is returned.

    #     Args:
    #         start: start position for each axis
    #         stop: stop position for each axis
    #             The slices are all guaranteed lie inside the array boundaries:
    #             0 ≤ start ≤ stop ≤ shape
    #     """
    #     start = np.fromiter((start_ if sz != 1 else 0 for start_, sz in zip(start, self.shape)), dtype=int)
    #     stop = np.fromiter((stop_ if sz != 1 else 1 for stop_, sz in zip(stop, self.shape)), dtype=int)
    #     return self._slice(start, stop)

    def __setitem__(self, slices: indexing_type, value):
        """Set the data of the array with the specified slices.

        The slice indices are numpy-style.
        """
        if not isinstance(slices, tuple):
            slices = (slices,)
        if all(not isinstance(s, slice) for s in slices):
            # convert integer indices to slices, to avoid collapsing the dimension
            slices = tuple(slice(s, s + 1) for s in slices)  # type: ignore # pyright bug?
        self[slices].copy_from(value)

    @property
    def ndim(self):
        """Number of dimensions"""
        return len(self.shape)

    @property
    def size(self):
        """Total number of elements"""
        return np.prod(self.shape)

    def norm_squared(self) -> float:
        """Returns the squared norm of the array, defined as the sum of the squared absolute values of the elements."""
        return float(self.inner_product(self).real)  # remove small imaginary part if present

    @abstractmethod
    def inner_product(self, other: "Array") -> complex:
        """Returns the inner product of this array with another array, defined as the sum of the products of the elements."""
        ...

    def slice_along_axis(self, axis: int, selection: slice | int) -> "Array":
        """Returns a slice of the array along one axis.

        This is a helper function for slicing the array along one axis, which is used in the implementation of the __getitem__ method.
        The slice is specified as a slice object or an integer index. If the slice is an integer index, the returned array has one less dimension than the original array.

        Args:
            axis: the axis along which to slice
            selection: the slice to apply along the specified axis
            is_integer: whether the slice is an integer index
        """
        # todo: simplify transpose -> moveaxis / rollaxis
        to_axes = tuple(i for i in range(self.ndim))
        from_axes = (axis,) + tuple(i for i in range(self.ndim) if i != axis)
        retval = self.transpose(from_axes, to=to_axes)[selection]
        if isinstance(selection, slice):
            # transpose back if the dimension is not removed
            retval = retval.transpose(to_axes, to=from_axes)
        return retval

    # @abstractmethod
    # def _slice(self, start: np.ndarray, stop: np.ndarray) -> "Array":
    #     """Returns a slice of the array.

    #     Args:
    #         start: start position for each axis
    #         stop: stop position for each axis
    #             The slices are all guaranteed lie inside the array boundaries:
    #             0 ≤ start ≤ stop ≤ shape
    #     """
    #     ...

    @abstractmethod
    def copy_from(self, source):
        """Copy the data from another source

        It is up to the implementation to decide if the type and format of the source are acceptable, and to perform any necessary conversions.
        Args:
            source: the data to copy from. This may be a scalar, a numpy array, or another Array object, or anything else that the backend supports.
        """
        ...

    def copy_to(self, out: "Array"):
        """Copy the data to the output array

        By default, this just calls `out.copy_from(self)`.
        However, array implementations may override it to enable copying to outputs
        that don't 'know' about the input type. (see SparseArray for an example)
        """
        out.copy_from(self)

    @abstractmethod
    def gather(self) -> NDArray[np.number]:
        """Return the data as a numpy array"""
        ...

    @property
    @abstractmethod
    def is_full(self):
        """Returns True if the array is fully populated with data

        True means that the array can be overwritten with full data. For sparse or constant arrays return False.
        """
        ...

    def roll_axis(self, count: int = -1) -> "Array":
        """Transposes the array by rolling all axes to the right (towards higher indices) by the specified count.

        Args:
            count: the number of times to roll the axes. When negative, rolls to the left (towards lower indices).
                default is -1, which rolls the axes to the left by one position, 'selecting' the next axis of the array.

        This function can be used to quickly isolate an axis (putting it at the front),
        and then roll the axes back to their original order:
        ```
        # roll axis 2 to the front
        x_rolled = x.roll_axis(-2)

        # do something with x_rolled, which now has the original axis 2 at the front

        # roll the axes back to their original order
        x = x_rolled.roll_axis(2)
        ```

        The function can also be called in a loop over all dimensions:
        ```
        for _ in range(x.ndim):
            x[0] = 5  # example of modifying the first element along the d'th axis, which is now at the front after rolling
            x = x.roll_axis() # roll to the next axis (default count = -1)
        ```
        In this case, make sure to call the function with the same count as the number of dimensions,
        to roll all axes back to their original order at the end of the loop.
        """
        ...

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
        self,
        axes: int | Sequence[int | None],
        to: int | Sequence[int] | np.typing.NDArray[np.integer] | None = None,
        ndim: int | None = None,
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
        if ndim is None:
            ndim = np.max(to) + 1 if to is not None else len(axes)
        elif ndim < self.ndim:  # type: ignore # failed to infer that ndim is not None
            raise ValueError("ndim cannot be lower than the dimensionality of the source array (length of 'axes')")

        # now place each of the axes in the correct order, and add broadcast axes if needed
        full_from = np.full(ndim, np.newaxis)  # type: ignore # failed to infer that ndim is not None
        if to is not None:
            to = np.atleast_1d(np.asarray(to))
            full_from[to] = axes
        else:
            full_from[-len(axes) :] = axes

        from_axes = tuple(a for a in full_from if a is not None)
        new_axes = tuple(i for i, a in enumerate(full_from) if a is None)
        shape = tuple(self.shape[a] if a is not None else 1 for a in full_from)
        return tuple(from_axes), tuple(new_axes), shape

    # region Functions that have a default implementation in terms of other functions
    def lerp(self, b: "Array | scalar", weight: "Array | scalar", /, *, out: "Array"):
        """Computes out = (1-weight)·self + weight·b = self + weight · (b-self)

        Note: this default implementation only works for scalar weights.
        This function is implemented in terms of the mix function by default,
        but can be overridden by backends for better performance.
        """
        if isinstance(weight, Array):
            raise NotImplementedError("lerp with array weights is not implemented by the default implementation")
        self.mix(1.0 - weight, b, weight, out=out)

    def add(self, b: "Array | scalar", /, *, out: "Array"):
        """Computes self + b

        This function is implemented in terms of the mix function by default,
        but can be overridden by backends for better performance.
        """
        self.mix(1.0, b, 1.0, out=out)
        raise NotImplementedError(f"add not implemented for arrays of type ({type(self)}, {type(b)})->{type(out)}")

    def subtract(self, b: "Array | scalar", /, *, out: "Array"):
        """Computes self - b

        This function is implemented in terms of the mix function by default,
        but can be overridden by backends for better performance.
        """
        self.mix(1.0, -1.0, b, out=out)

    def scale(self, alpha: scalar, /, *, offset: "Array | scalar" = 0.0, out: "Array"):
        """Computes out = α·self + offset

        This function is implemented in terms of the mix function by default,
        but can be overridden by backends for better performance.
        """
        self.mix(alpha, 1.0, offset, out=out)

    def multiply(self, b: "Array | scalar", /, *, out: "Array"):
        """Computes out = a*b

        This function is implemented in terms of the mix function by default,
        but can be overridden by backends for better performance.
        """
        self.mix(b, 0.0, 0.0, out=out)

    @abstractmethod
    def mix(self, alpha: "Array | scalar", beta: "Array | scalar", b: "Array | scalar", /, *, out: "Array"):
        """Computes out = α·self + β·b

        This function must be implemented by the backend.
        It is used as the basis for the default implementations of add, subtract, scale, and multiply.
        """
        ...

    def divide(self, b: "Array | scalar", /, *, out: "Array"):
        """Computes out = self/b

        Support for this function is optional. Not all array types may support it.
        """
        raise NotImplementedError(f"divide not implemented for arrays of type ({type(self)}, {type(b)}), {type(out)}")

    def matmul(self, matrix: "Array", /, *, axis: int, out: "Array"):
        """Matrix multiplication along one axis.

        Treats the 1D slices along the specified axis as vectors, and left-multiplies them by the matrix.
        The matrix should have a shape of (M, N), where N is the size of the input slices along the specified axis,
        and M is the size of the output slices along the same axis.
        todo: add support for matrix fields

        Support for this function is optional. Not all array types may support it.
        """
        raise NotImplementedError(
            f"matmul not implemented for arrays of type ({type(self)}, {type(matrix)})->{type(out)}"
        )

    def enclosing_circle(self, enforce_gain_free=False) -> tuple[complex, float]:
        """Computes a circle enclosing all complex values in the array

        todo: remove from Array class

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

    def fft(self, /, *, axes: tuple[int, ...], out: "Array"):  # noqa unused arguments
        """Perform an FFT along the specified axis"""
        raise NotImplementedError(f"fft not implemented for {type(self)}->{type(out)}")

    def ifft(self, /, *, axes: tuple[int, ...], out: "Array"):  # noqa unused arguments
        """Perform an inverse FFT along the specified axis"""
        raise NotImplementedError(f"ifft not implemented for {type(self)}->{type(out)}")


class Backend(ABC):
    """Backend for computations.
    Available backends:
    - numpy: single and double precision.
    - cupy: single and double precision. Each Backend is associated with a specific GPU device.
    """

    def __init__(self, dtype):
        self.dtype = np.dtype(dtype)
        self.cdtype = np.complex128 if self.dtype == np.float64 else np.complex64

    @abstractmethod
    def allocate(
        self,
        data: np.ndarray | scalar | None,
        shape: shape_like | None = None,
        is_complex: bool | None = None,
        copy: bool = True,
    ) -> Array:
        """Allocate a new data array and initialize it with 'data'

        Args:
            shape: shape of the array to allocate.
            data: data to initialize the array with.
                This may be a scalar, a numpy array, or another Array object, or anything else that the backend supports.
                When 'None' is passed, the array is not initialized.
            complex: whether to create a complex array.
                When None, use the complexity of the input data, treating 'None' as real.
            kwargs: optional parameters to change in the new array, such as shape (todo: or labels)
        """
        ...

    def __repr__(self):
        return f"{self.__class__.__name__}({self.dtype})"


# endregion
