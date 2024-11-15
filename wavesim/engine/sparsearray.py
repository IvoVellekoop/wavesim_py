from typing import Sequence
import numpy as np

from .array import Array, copy, scalar, scale, Factory
from .constantarray import ConstantArray
from .dispatcher import dispatch
from .index_utils import shape_like, slices_to_pos, pos_to_slices
from .numpyarray import NumpyArray


class SparseArray(Array):
    """A sparse array that can be used to represent a sum of arrays at different positions."""

    def __init__(
        self, data: Array | Sequence[Array], /, *, at: shape_like | Sequence[shape_like], shape: shape_like, dtype=None
    ):
        if isinstance(data, Array):
            data = (data,)
            at = (at,)
        self.data = tuple(data)
        self.positions = tuple(at)
        if len(self.data) != len(self.positions):
            raise ValueError("The number of arrays and positions must match")
        if len(self.data) > 0:
            dtype = self.data[0].dtype
        elif dtype == None:
            raise ValueError("dtype must be specified when no arrays are provided")

        # all arrays must have the same number of dimensions and data type
        # they should also fit within the specified shape
        for a, pos in zip(self.data, self.positions):
            pos = np.asarray(pos)
            if any(pos < 0) or any(pos + a.shape > shape):
                raise ValueError(
                    f"Array of shape {a.shape} at position {pos} does not fit within the specified shape {shape}"
                )
            if a.ndim != len(shape):
                raise ValueError(f"Array of shape {a.shape} at position {pos} has the wrong number of dimensions")
            if a.dtype != dtype:
                raise ValueError("All arrays must have the same data type")

        super().__init__(shape=shape, dtype=dtype, at=at)

    def gather(self) -> np.ndarray:
        result = NumpyArray(None, shape=self.shape, dtype=self.dtype)
        copy(self, out=result)
        return result.gather()

    def _slice(self, slices: tuple[slice, ...]) -> Array:
        data = []
        at = []
        start, stop = slices_to_pos(slices, self.shape)
        for a, pos in zip(self.data, self.positions):
            # convert to array-relative position and crop slices to fit within the array
            pos = np.asarray(pos)
            relative_start = np.maximum(start - pos, 0)
            relative_stop = np.minimum(stop - pos, a.shape)
            if all(relative_start < relative_stop):
                data.append(a[pos_to_slices(relative_start, relative_stop)])
                at.append(tuple(np.maximum(pos - start, 0)))

        shape = [s.stop - s.start for s in slices]
        if len(data) == 0:
            return ConstantArray(0.0, shape=shape)
        return SparseArray(data, at=at, shape=shape)

    def transpose(
        self, axes: int | Sequence[int | None], *, to: int | Sequence[int] | None = None, ndim: int | None = None
    ) -> Array:
        from_axes, new_axes, shape = self._parse_transpose(axes, to, ndim)

        def transpose_position(p):
            p = np.asarray(p)[from_axes]  # shuffle the axes
            for i in new_axes:  # insert new axes (pos = 0)
                p = np.insert(p, i, 0)
            return tuple(p)

        data = [a.transpose(axes, to=to, ndim=ndim) for a in self.data]
        positions = [transpose_position(p) for p in self.positions]
        return SparseArray(data, at=positions, shape=shape)

    def blocked(self):
        """Generator that iterates over all blocks, returning slice, block for each block"""
        for a, pos in zip(self.data, self.positions):
            yield pos_to_slices(pos, np.add(pos, a.shape)), a

    def __add__(self, other: "SparseArray"):
        """Combines two sparse arrays into a new one containing the blocks of both arrays."""
        if self.shape != other.shape or self.dtype != other.dtype:
            raise ValueError("The arrays must have the same shape and dtype")
        data = self.data + other.data
        positions = self.positions + other.positions
        return SparseArray(data, at=positions, shape=self.shape)

    @property
    def is_full(self):
        return False

    def factory(self) -> Factory:
        raise NotImplementedError("SparseArray does not support cloning")

    @staticmethod
    def point(*, value: scalar = 1.0, at: shape_like, shape: shape_like, dtype=None):
        """Creates a sparse array containing a single point."""
        return SparseArray(ConstantArray(value, shape=(1,) * len(shape), dtype=dtype), at=at, shape=shape)


@dispatch
def mix(
    alpha: scalar, a: SparseArray | Array | scalar, beta: scalar, b: SparseArray | Array | scalar, /, *, out: Array
):
    """Computes out->α·a + β·b."""

    # first scale the non-sparse part and store in out
    if not isinstance(b, SparseArray):
        scale(beta, b, 0.0, out=out)
    elif not isinstance(a, SparseArray):
        scale(alpha, a, 0.0, out=out)
    else:
        copy(0.0, out=out)

    # then add the sparse parts
    if isinstance(a, SparseArray):
        for slices, a_ in a.blocked():
            mix(alpha, a_, 1.0, out[slices], out=out[slices])
    if isinstance(b, SparseArray):
        for slices, b_ in b.blocked():
            mix(1.0, out[slices], beta, b_, out=out[slices])


@dispatch
def multiply(a: SparseArray | Array | scalar, b: SparseArray | Array | scalar, /, *, out: Array):
    """Computes out = a*b"""
    if out is a or out is b:
        raise NotImplementedError("The output array must be different from the input arrays")

    copy(0.0, out=out)
    if isinstance(a, SparseArray):
        for slices, a_ in a.blocked():
            b_ = b[slices] if isinstance(b, Array) else b  # todo include in 'blocked'
            multiply(a_, b_, out=out[slices])
    else:
        for slices, b_ in b.blocked():
            a_ = a[slices] if isinstance(a, Array) else a
            multiply(a_, b_, out=out[slices])


@dispatch
def inner_product(a: SparseArray | Array, b: SparseArray | Array, /) -> complex:
    inner = 0.0
    if isinstance(a, SparseArray):
        for slices, a_ in a.blocked():
            b_ = b[slices] if isinstance(b, Array) else b
            inner += inner_product(a_, b_)
    elif isinstance(b, SparseArray):
        for slices, b_ in b.blocked():
            a_ = a[slices] if isinstance(a, Array) else a
            inner += inner_product(a_, b_)

    # todo: optimize for a==b
    return inner.real if a is b else inner  # remove small imaginary part if present


@dispatch
def copy(value: np.ndarray | scalar, /, *, out: SparseArray):
    """Copies data from a numpy array into this Array."""
    raise ValueError("Copying data into a SparseArray is not supported")


@dispatch
def copy(value: SparseArray, /, *, out: Array):
    """Copies data from a SparseArray into another Array."""
    copy(0.0, out=out)
    for slices, block in value.blocked():
        copy(block, out=out[slices])


@dispatch
def scale(alpha: scalar, a: SparseArray, offset: scalar, /, *, out: Array):
    """Computes out = α·a + offset"""
    copy(offset, out=out)
    for slices, a_ in a.blocked():
        scale(alpha, a_, offset, out=out[slices])
