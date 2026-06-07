from typing import Sequence
import numpy as np

from .array import Array, scalar, Backend
from .index_utils import shape_like
from .numpyarray import NumpyArray


class SparseArray(Array):
    """A sparse array that can be used to represent a sum of arrays at different positions.

    Note: for the included arrays, a size of 1 is _not_ broadcast to the full shape.
    Note: if the number of dimensions of the included arrays is less than the number of dimensions of the sparse array,
        the missing dimensions are automatically added as new axes at the start of the array.
    Note: if multiple of the arrays overlap, the behavior is undefined.
        The user should remove any overlap before creating the SparseArray.
        todo: add input check, or add support for overlapping arrays (by summing them up in the constructor)
    """

    def __init__(
        self,
        data: Array | Sequence[Array],
        /,
        *,
        at: shape_like | Sequence[shape_like],
        shape: shape_like,
        dtype=None,
    ):
        if isinstance(data, Array):
            data = (data,)
        else:
            data = tuple(data)
            if not all(isinstance(a, Array) for a in data):
                raise TypeError("data must be an Array or a sequence of Arrays")

        self.data = data
        self.positions = np.asarray(at).reshape(-1, len(shape))
        if len(self.data) != len(self.positions):
            raise ValueError("The number of arrays and positions must match")
        if len(self.data) == 0:
            if dtype is None:
                raise ValueError("dtype must be specified when no arrays are provided")
            self.positions = np.zeros((0, len(shape)), dtype=int)
        else:
            dtype = self.data[0].dtype if dtype is None else dtype
            if self.positions.dtype.kind != "i":
                raise TypeError("Positions must be integers")

        # all arrays must have the same number of dimensions and data type
        # they should also fit within the specified shape
        for a, pos in zip(self.data, self.positions):
            if a.ndim != len(shape):
                if a.ndim > len(shape):
                    raise ValueError(
                        f"Array of shape {a.shape} at position {pos} has too many dimensions for the specified shape {shape}"
                    )
                # add new axes at the start of the array
                a = a.transpose(axes=[np.newaxis] * (len(shape) - a.ndim) + list(range(a.ndim)))
            if any(pos < 0) or any(pos + a.shape > shape):  # noqa type inference bug
                raise ValueError(
                    f"Array of shape {a.shape} at position {pos} does not fit within the specified shape {shape}"
                )
            if a.dtype != dtype:
                raise ValueError("All arrays must have the same data type")

        super().__init__(shape=shape, dtype=dtype, at=at)

    def gather(self) -> np.ndarray:
        result = NumpyArray(None, shape=self.shape, dtype=self.dtype)
        result.copy_from(0.0)  # first set the output to zero, then add the sparse parts
        for a_, out_ in blocked(self, result):
            out_.copy_from(a_.gather())
        return result.gather()

    def _slice(self, start: np.ndarray, stop: np.ndarray) -> Array:
        data = []
        at = []
        for a, pos in zip(self.data, self.positions):
            # convert to array-relative position and crop slices to fit within the array
            relative_start = np.maximum(start - pos, 0)
            relative_stop = np.minimum(stop - pos, a.shape)
            if all(relative_start < relative_stop):  # noqa
                data.append(a._slice(relative_start, relative_stop))
                at.append(tuple(np.maximum(pos - start, 0)))

        shape = stop - start
        return SparseArray(data, at=at, shape=shape, dtype=self.dtype)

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

    def __add__(self, other: "SparseArray | None"):
        """Combines two sparse arrays into a new one containing the blocks of both arrays."""
        if other is None:
            return self

        data = self.data + other.data
        positions = np.concat((self.positions, other.positions))
        return SparseArray(data, at=positions, shape=self.shape)

    def __radd__(self, other: "SparseArray | None"):
        """Combines two sparse arrays into a new one containing the blocks of both arrays."""
        if other is None:
            return self
        return other.__add__(self)

    def inner_product(self, other: Array) -> complex:
        inner = 0.0
        for a_, b_ in blocked(self, other):
            inner += a_.inner_product(b_)

        return inner.real if self is other else inner  # remove small imaginary part if present

    def mix(self, alpha: scalar, beta: Array | scalar, b: Array | scalar, /, *, out: Array):
        """Computes out->α·a + β·b."""

        # first handle the non-sparse part β·b, then add the sparse parts
        if not isinstance(b, Array):
            if isinstance(beta, Array):
                beta.multiply(b, out=out)
            else:
                out.copy_from(beta * b)  # both scalar
        else:
            b.multiply(beta, out=out)

        # then add the sparse parts
        for a_, out_ in blocked(self, out):
            a_.scale(alpha, offset=out_, out=out_)

    def multiply(self, b: "Array | scalar", /, *, out: Array):
        """Computes out = a*b

        The output should be a full array, or this array itself.
        """
        if out is not self:
            out.copy_from(0.0)
        for a_, b_, out_ in blocked(self, b, out):
            a_.multiply(b_, out=out_)

    def add(self, b: "Array | scalar", /, *, out: Array):
        """Computes out = a+b"""
        # copy b, then add the sparse parts
        out.copy_from(b)
        for a_, out_ in blocked(self, out):
            a_.add(out_, out=out_)

    def subtract(self, b: "Array | scalar", /, *, out: Array):
        """Computes out = self - b"""
        # start with -b, then add  the sparse parts
        if isinstance(b, Array):
            b.scale(-1, out=out)
        else:
            out.copy_from(-b)
        for a_, out_ in blocked(self, out):
            a_.add(out_, out=out_)

    @property
    def is_full(self):
        return False

    def copy_from(self, source):
        raise NotImplementedError("SparseArray does not support copying from another array")

    def copy_to(self, out: Array):
        """Copies the sparse array to a full array."""
        out.copy_from(0.0)  # first set the output to zero, then add the sparse parts
        for a_, out_ in blocked(self, out):
            out_.copy_from(a_)

    def factory(self) -> Backend:
        raise NotImplementedError("SparseArray does not support cloning")

    @staticmethod
    def point(*, value: scalar = 1.0, at: shape_like, shape: shape_like, backend: Backend):
        """Creates a sparse array containing a single point."""
        return SparseArray(backend.allocate(value, shape=(1,) * len(shape)), at=at, shape=shape)


def blocked(*args):
    """Generator that iterates over all blocks, returning slice, block for each block
    Args:
        args: Arrays to iterate over. The first array should be a sparsearray
    """
    for a, pos in zip(args[0].data, args[0].positions):
        stop = np.add(pos, a.shape)
        yield a, *tuple(b._slice(pos, stop) if isinstance(b, Array) else b for b in args[1:])
