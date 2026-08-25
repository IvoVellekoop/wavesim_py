from typing import Sequence, overload
import numpy as np
from numpy.typing import ArrayLike, NDArray

from wavesim.engine.array import Array, scalar, Backend, array_index, array_slices, copy
from wavesim.engine.index_utils import shape_like, slices_to_pos
from wavesim.engine.numpyarray import NumpyArray


class SparseArray(Array):
    def __init__(
        self,
        data: Array | Sequence[Array],
        /,
        *,
        at: ArrayLike,
        shape: shape_like | None = None,
        dtype: np.dtype | None = None,
    ):
        """A sparse array that can be used to represent a sum of arrays at different positions.

        Note: for the included arrays, a size of 1 is _not_ broadcast to the full shape.
        Note: if the number of dimensions of the included arrays is less than the number of dimensions of the sparse array,
            the missing dimensions are automatically added as new axes at the start of the array.
        Note: if multiple of the arrays overlap, the behavior is undefined.
            The user should remove any overlap before creating the SparseArray.
            todo: add input check, or add support for overlapping arrays (by summing them up in the constructor)

            Args:
                data: An array or sequence of arrays to include in the sparse array.
                    The arrays should all have the same data type, and the same number of dimensions
                    (or fewer dimensions than the sparse array, in which case new axes are added at the start of the array).
                at: A shape_like or sequence of shape_like, the positions of the arrays in the sparse array.
                    Each shape_like should have the same number of dimensions as the sparse array.
                shape: The shape of the sparse array. If None, the shape is chosen as the smallest bounding box that includes all arrays.
                    If specified, the arrays should fit within the specified shape at their given positions.
        """
        self.data = [data] if isinstance(data, Array) else list(data)
        if len(self.data) == 0:
            if shape is None or dtype is None:
                raise ValueError("Shape and dtype must be specified when data is empty")
            self.positions = np.empty((0, len(shape)), dtype=int)
        else:
            self.positions = np.atleast_2d(at)
            if len(self.data) != len(self.positions):
                raise ValueError("The number of arrays and positions must match")
            if self.positions.dtype.kind != "i":
                raise TypeError("Positions must be integers")
            if any(not isinstance(a, Array) for a in self.data):
                raise TypeError("All data must be WaveSim Arrays")

        # all arrays must have the same number of dimensions and data type
        # they should also fit within the specified shape (if given)
        # if the data block has fewer dimensions than the array shape add new axes at the start of the array
        ndim = self.positions.shape[1]
        inferred_shape = np.zeros(ndim, dtype=int)
        dtype = dtype or self.data[0].dtype
        for i in range(len(self.data)):
            a = self.data[i]
            pos = self.positions[i]
            inferred_shape = np.maximum(inferred_shape, pos + a.shape)
            if a.dtype != dtype:
                raise ValueError("All arrays must have the same data type")
            if a.ndim > ndim:
                raise ValueError(f"Array of shape {a.shape} at {pos} has too many dimensions (expecting {ndim})")
            elif a.ndim < ndim:
                self.data[i] = a.roll_axis(0, ndim=ndim)  # todo: not tested

        if shape is None:
            shape = tuple(inferred_shape)
        else:
            shape = tuple(shape)
            if np.any(inferred_shape > shape):
                raise ValueError(
                    f"The provided shape {shape} is too small to fit all arrays, which require at least {inferred_shape}"
                )

        # check if the arrays overlap if so, split them up into non-overlapping parts
        # todo: make more efficient and/or allow skipping (e.g. not needed when slicing an existing SparseArray)
        for i in range(len(self.data)):
            for j in range(i + 1, len(self.data)):
                p1, p2 = self.positions[i], self.positions[j]
                e1, e2 = self.data[i].shape + p1, self.data[j].shape + p2
                for d in range(ndim):
                    if not (
                        p1[d] <= p2[d] < e1[d]
                        or p1[d] < e2[d] <= e1[d]
                        or p2[d] < p1[d] <= e2[d]
                        or p2[d] < e1[d] <= e2[d]
                    ):
                        break
                else:  # all dimensions checked, arrays overlap
                    raise ValueError(
                        f"Arrays at positions {p1} and {p2} overlap, which is not supported. Please split them into non-overlapping parts before creating the SparseArray."
                    )

        super().__init__(shape=shape, dtype=dtype)

    def gather(self) -> NDArray[np.number]:
        result = NumpyArray(None, shape=self.shape, dtype=self.dtype)
        copy(result, 0.0)  # first set the output to zero, then add the sparse parts
        for a_, out_ in blocked(self, result):
            copy(out_, a_.gather())
        return result.gather()

    @overload
    def __getitem__(self, key: array_index) -> scalar: ...

    @overload
    def __getitem__(self, key: array_slices) -> "Array": ...

    def __getitem__(self, key: array_slices) -> "Array | scalar":
        data = []
        at = []
        indices = np.array(slices_to_pos(key, shape=self.shape))

        # for each of blocks, select the appropriate subvolume
        for a, pos in zip(self.data, self.positions):
            rel_start = np.maximum(indices[:, 0] - pos, 0)
            rel_stop = np.minimum(indices[:, 1] - pos, a.shape)
            if np.any(rel_start >= rel_stop):  # slice is out of bounds, skip the block completely
                continue
            sub_slices = tuple(
                slice(start, stop) if is_slice else start
                for start, stop, is_slice in zip(rel_start, rel_stop, indices[:, 2])
            )
            sub_pos = np.maximum(pos - indices[:, 0], 0)[indices[:, 2] != 0]
            data.append(a[*sub_slices])
            at.append(sub_pos)

        shape = tuple(int(s_stop - s_start) for s_start, s_stop, s_is_slice in indices if s_is_slice)
        if not shape:  # selected a single element, return a scalar
            value: scalar = data[0] if data else 0.0
            return value

        if len(at) == 1 and (at[0] == 0).all() and data[0].shape == shape:
            return data[0]  # the array is no longer sparse, return the single array directly
        return SparseArray(data, at=at, shape=shape, dtype=self.dtype)

    def roll_axis(self, count: int = -1, ndim: int | None = None) -> Array:
        # pad and transpose shape and positions
        shape = self.shape
        pos = self.positions
        if ndim is not None:
            shape = (1,) * (ndim - len(shape)) + shape  # add new axes at the start of the shape
            pos = np.pad(pos, ((0, 0), (ndim - len(self.shape), 0)))
        positions = np.roll(pos, count, axis=1)
        shape = np.roll(shape, count)

        # transpose the blocks themselves
        data = tuple(d.roll_axis(count, ndim=ndim) for d in self.data)

        # transpose shape and position
        return SparseArray(data, at=positions, shape=shape, dtype=self.dtype)

    def transpose(self, axes: Sequence[int]) -> Array:  # todo: not tested
        data = [a.transpose(axes) for a in self.data]
        a = np.atleast_1d(axes)
        positions = self.positions[:, a]
        return SparseArray(data, at=positions, shape=np.asarray(self.shape)[a], dtype=self.dtype)

    def __add__(self, other: "SparseArray | None"):
        """Combines two sparse arrays into a new one containing the blocks of both arrays.

        If the arrays have overlapping blocks, an error is raised.
        Args:
            other: The other sparse array to add. If None, returns self. This is useful for summing a list of sparse arrays using sum() or functools.reduce().
        """
        if other is None:  # todo: not tested
            return self
        data = self.data + other.data
        positions = np.concat((self.positions, other.positions))
        shape = np.maximum(self.shape, other.shape)
        return SparseArray(data, at=positions, shape=shape)  # type: ignore

    def __radd__(self, other: "SparseArray | None"):  # todo: not tested
        """Combines two sparse arrays into a new one containing the blocks of both arrays."""
        if other is None:
            return self
        return other.__add__(self)

    def inner_product(self, other: Array) -> complex:  # todo: not tested
        inner = 0.0
        for a_, b_ in blocked(self, other):
            inner += a_.inner_product(b_)

        return inner.real if self is other else inner  # remove small imaginary part if present

    def mix(self, alpha: Array | scalar, beta: Array | scalar, b: Array | scalar, /, *, out: Array):
        """Computes out->α·a + β·b."""

        # first handle the non-sparse part β·b, then add the sparse parts
        if not isinstance(b, Array):
            if isinstance(beta, Array):
                beta.multiply(b, out=out)  # todo: not tested
            else:
                copy(out, beta * b)  # both scalar
        else:
            b.multiply(beta, out=out)

        # then add the sparse parts
        for a_, alpha_, out_ in blocked(self, alpha, out):
            a_.scale(alpha_, offset=out_, out=out_)

    def multiply(self, b: "Array | scalar", /, *, out: Array):
        """Computes out = a*b

        The output should be a full array, or this array itself.
        """
        if out is not self:
            copy(out, 0.0)
        for a_, b_, out_ in blocked(self, b, out):
            a_.multiply(b_, out=out_)

    def divide(self, b: "Array | scalar", /, *, out: Array):
        """Computes out = a/b

        The output should be a full array, or this array itself.
        """
        if out is not self:
            copy(out, 0.0)
        for a_, b_, out_ in blocked(self, b, out):
            a_.divide(b_, out=out_)

    def matmul(self, matrix: Array, /, *, axis: int, out: Array):
        raise NotImplementedError(
            "Matrix multiplication is not implemented for SparseArray. Please convert to a full array first using gather() or copy()."
        )

    def lerp(self, b: "Array | scalar", alpha: scalar, /, *, out: Array):
        """Computes out = (1-α)·a + α·b"""
        if out is not self:
            if isinstance(b, Array):
                b.multiply(alpha, out=out)
            elif isinstance(alpha, Array):
                alpha.multiply(b, out=out)
            else:
                copy(out, alpha * b)
        for a_, b_, alpha_, out_ in blocked(self, b, alpha, out):
            a_.lerp(b_, alpha_, out=out_)

    def add(self, b: "Array | scalar", /, *, out: Array):
        """Computes out = a+b"""
        # copy b, then add the sparse parts
        copy(out, b)
        for a_, out_ in blocked(self, out):
            a_.add(out_, out=out_)

    def subtract(self, b: "Array | scalar", /, *, out: Array):
        """Computes out = self - b"""
        # start with -b, then add  the sparse parts
        if isinstance(b, Array):
            b.scale(-1, out=out)
        else:
            copy(out, -b)  # todo: not tested
        for a_, out_ in blocked(self, out):
            a_.add(out_, out=out_)

    @property
    def is_full(self):
        return False

    def _copy_from(self, source):
        # copying to a sparse array is not supported
        return NotImplemented

    def _copy_to(self, out: Array):
        """Copies the sparse array to a full array."""
        copy(out, 0.0)  # first set the output to zero, then add the sparse parts
        for a_, out_ in blocked(self, out):
            copy(out_, a_)

    @staticmethod
    def point(*, value: scalar = 1.0, at: shape_like, shape: shape_like, backend: Backend):
        """Creates a sparse array containing a single point."""
        return SparseArray(backend.allocate(value, shape=(1,) * len(at)), at=at, shape=shape)


def blocked(*args):
    """Generator that iterates over all blocks, returning slice, block for each block
    Args:
        args: Arrays to iterate over. The first array should be a sparsearray
    """

    # loop over all subarrays of the sparse array
    for a, pos in zip(args[0].data, args[0].positions):
        # construct slices that correspond to the subarray. Todo: store these along with the array since they don't change after creation
        slices = tuple(slice(p, p + s) if sa != 1 else slice(None) for p, s, sa in zip(pos, a.shape, args[0].shape))

        # slice each of the other arrays. If the array has length=1 along some dimension, treat that as broadcast axis.
        def _slice(b_data):
            if not isinstance(b_data, Array):
                return b_data  # b is a scalar, don't slice
            b_slices = tuple(s if sb != 1 else slice(None) for s, sb in zip(slices, b_data.shape))
            return b_data[b_slices]

        # enable broadcasting
        yield a, *tuple(_slice(b) for b in args[1:])
