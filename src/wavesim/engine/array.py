from abc import ABC, abstractmethod
from types import NotImplementedType
from typing import Sequence, overload

import numpy as np
from numpy.typing import NDArray

from wavesim.engine.index_utils import shape_like, array_index, array_slices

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
    def __getitem__(self, key: array_index) -> scalar: ...

    @overload
    def __getitem__(self, key: array_slices) -> "Array": ...

    def __getitem__(self, key) -> "Array | scalar":
        """Return a view of the array with the specified slices.

        Args:
            numpy-style indexing expression, which can be a single integer or slice, a tuple of integer/slice objects

        Raises:
            IndexError: if the slice is out of bounds
        """
        raise NotImplementedError(f"__getitem__ not implemented for {type(self)}")

    def __setitem__(self, slices: array_slices, value):
        """Set the data of the array with the specified slices.

        The slice indices are numpy-style.
        """
        if not isinstance(slices, tuple):
            slices = (slices,)
        if all(not isinstance(s, slice) for s in slices):
            # convert integer indices to slices, to avoid collapsing the dimension
            slices = tuple(slice(s, s + 1) for s in slices)  # type: ignore # type checker cannot see that 'slices' are all ints here
        copy(self[slices], value)

    @property
    def ndim(self):
        """Number of dimensions"""
        return len(self.shape)

    @property
    def size(self):
        """Total number of elements"""
        return np.prod(self.shape)

    def edge_slice(self, dim: int, side: int, width: int) -> "Array":
        """Returns a view of the Array for the edge region along the specified dimension and side.
        Args:
            dim: The dimension along which to select the edge region.
            side: The side of the edge region to select, either -1 for the left edge or 1 for the right edge.
            width: The width of the edge region to select.
        """
        return self[
            tuple(
                slice(None) if i != dim else (slice(-width, None) if side == 1 else slice(None, width))
                for i in range(self.ndim)
            )
        ]

    def norm_squared(self) -> float:
        """Returns the squared norm of the array, defined as the sum of the squared absolute values of the elements."""
        return float(self.inner_product(self).real)  # remove small imaginary part if present

    @abstractmethod
    def inner_product(self, other: "Array") -> complex:
        """Returns the inner product of this array with another array, defined as the sum of the products of the elements."""
        ...

    def slice_along_axis(self, axis: int, selection: slice | int) -> "Array | scalar":
        """Returns a slice of the array along one axis.

        This is a helper function for slicing the array along one axis, which is used in the implementation of the __getitem__ method.
        The slice is specified as a slice object or an integer index. If the slice is an integer index, the returned array has one less dimension than the original array.

        Args:
            axis: the axis along which to slice
            selection: the slice to apply along the specified axis
            is_integer: whether the slice is an integer index
        """
        # roll the selected axis to the front and make the selection
        retval = self.roll_axis(-axis)[selection]

        # roll back to the original position
        if isinstance(retval, Array):
            return retval.roll_axis(axis)
        else:
            return retval

    # def item(self) -> float | complex:
    #     """Returns the single element of the array as a scalar.

    #     This is a helper function for converting a 1-element array to a scalar, which is used in the implementation of the __getitem__ method.
    #     The array must have exactly one element, otherwise an error is raised.
    #     """
    #     if self.size != 1:
    #         raise ValueError(f"Cannot convert array with size {self.size} to scalar")
    #     return self.gather().item()

    def _copy_from(self, source) -> NotImplementedType | None:
        """Copy the data from another source

        It is up to the implementation to decide if the type and format of the source are acceptable, and to perform any necessary conversions.
        Do not call this function directly. Instead use the `copy` function.

        Args:
            source: the data to copy from. This may be a scalar, a numpy array, or another Array object, or anything else that the backend supports.
        Returns:
            None if the copy was successful, or NotImplemented if the source type is not supported.
        """
        return NotImplemented

    def _copy_to(self, out: "Array") -> NotImplementedType | None:
        """Copy the data to the output array

        It is up to the implementation to decide if the type and format of the output are acceptable, and to perform any necessary conversions.
        Do not call this function directly. Instead use the `copy` function.

        Args:
            out: the output array to copy to.
        """
        return NotImplemented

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

    def roll_axis(self, count: int = -1, ndim: int | None = None) -> "Array":
        """Transposes the array by rolling all axes to the right (towards higher indices) by the specified count.

        Args:
            count: the number of times to roll the axes. When negative, rolls to the left (towards lower indices).
                default is -1, which rolls the axes to the left by one position, 'selecting' the next axis of the array.
            ndim: the total number of dimensions in the output array.
                When larger than the the number of dimension in the input array,
                new axes are added to the start of the array *before* rolling.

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

        To extend a 1-d array to nd, and place the original axis at a specific position:
        ```
            # extend a 1-d array to 4-d, and place the original axis at position d
            x_rolled = x.roll_axis(count=d+1, ndim=4)
        ```
        """
        ...

    @abstractmethod
    def transpose(self, axes: int | Sequence[int]) -> "Array":
        """Returns a view of the data with the axes transposed

        Args:
            axes: new order of the axes.
                Each of the old axes must be present exactly once.
        """
        ...

    def lerp(self, b: "Array | scalar", weight: "Array | scalar", /, *, out: "Array"):
        """Computes out = (1-weight)·self + weight·b = self + weight · (b-self)

        Note: this default implementation only works for scalar weights.
        This function is implemented in terms of the mix function by default,
        but can be overridden by backends for better performance.
        """
        if isinstance(weight, Array):
            raise NotImplementedError("lerp with array weights is not implemented by the default implementation")
        self.mix(1.0 - weight, b, weight, out=out)  # todo: not tested

    def add(self, b: "Array | scalar", /, *, out: "Array"):
        """Computes self + b

        This function is implemented in terms of the mix function by default,
        but can be overridden by backends for better performance.
        """
        self.mix(1.0, b, 1.0, out=out)  # todo: not tested

    def subtract(self, b: "Array | scalar", /, *, out: "Array"):
        """Computes self - b

        This function is implemented in terms of the mix function by default,
        but can be overridden by backends for better performance.
        """
        self.mix(1.0, -1.0, b, out=out)  # todo: not tested

    def scale(self, alpha: "Array | scalar", /, *, offset: "Array | scalar" = 0.0, out: "Array"):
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
        self.mix(b, 0.0, 0.0, out=out)  # todo: not tested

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

    def fft(self, /, *, axes: tuple[int, ...], out: "Array"):
        """Perform an FFT along the specified axis"""
        raise NotImplementedError(f"fft not implemented for {type(self)}->{type(out)}")

    def ifft(self, norm: str = None, /, *, axes: tuple[int, ...], out: "Array"):
        """Perform an in-place inverse FFT along the specified axis"""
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
        data: np.ndarray | scalar | Array | None,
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


def copy(dst: Array, src):
    """Copy the data from src to dst, performing any necessary conversions.

    This is a helper function that calls the appropriate copy method on the source or destination array.
    The function first tries to call the _copy_from method of the source array, and if that returns NotImplemented,
    it calls the _copy_to method of the destination array.
    If both methods return NotImplemented, the source array is converted to a np.ndarray (using gather),
    and _copy_from is retried. If this also fails, a NotImplementedError is raised.

    Args:
        dst: the destination array to copy to
        src: the source array or scalar to copy from
    """
    if dst._copy_from(src) is None:
        return
    if isinstance(src, Array):
        if src._copy_to(dst) is None:
            return
        if dst._copy_from(src.gather()) is None:
            return

    raise NotImplementedError(f"Cannot copy from source of type {type(src)} to destination of type {type(dst)}")
