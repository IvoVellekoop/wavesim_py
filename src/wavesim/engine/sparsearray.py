from typing import Sequence, SupportsIndex, overload
import numpy as np
from numpy.typing import NDArray

from wavesim.engine.array import Array, scalar, Backend
from wavesim.engine.index_utils import shape_like, slices_to_pos
from wavesim.engine.numpyarray import NumpyArray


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
            at = (at,)  # type: ignore
        else:
            data = tuple(data)
            if not all(isinstance(a, Array) for a in data):
                raise TypeError("data must be an Array or a sequence of Arrays")

        if len(data) != len(at):
            raise ValueError("The number of arrays and positions must match")
        self.data = data
        if len(self.data) == 0:
            if dtype is None:
                raise ValueError("dtype must be specified when data is empty")
            self.positions = np.zeros((0, len(shape)), dtype=int)
        else:
            self.positions = np.asarray(at).reshape(-1, len(shape))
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

        # check if the arrays overlap if so, split them up into non-overlapping parts
        # todo: make more efficient and/or allow skipping (e.g. not needed when slicing an existing SparseArray)
        for i in range(len(self.data)):
            for j in range(i + 1, len(self.data)):
                p1, p2 = self.positions[i], self.positions[j]
                e1, e2 = self.data[i].shape + p1, self.data[j].shape + p2
                for d in range(len(shape)):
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
        result.copy_from(0.0)  # first set the output to zero, then add the sparse parts
        for a_, out_ in blocked(self, result):
            out_.copy_from(a_.gather())
        return result.gather()

    @overload
    def __getitem__(self, key: SupportsIndex | tuple[SupportsIndex, ...]) -> scalar: ...

    @overload
    def __getitem__(
        self,
        key: slice | SupportsIndex | tuple[slice | SupportsIndex, ...],
    ) -> "Array": ...

    def __getitem__(self, key):
        data = []
        at = []
        start, stop, is_integer = slices_to_pos(key, shape=self.shape)

        # for each of blocks, select the appropriate subvolume
        for a, pos in zip(self.data, self.positions):
            sub_slices = []
            sub_pos = []
            skip = False
            for s_start, s_stop, s_int, p, sa in zip(start, stop, is_integer, pos, a.shape):
                if s_int:
                    if s_start - p < 0 or s_start - p >= sa:  # slice is out of bounds, skip the block completely
                        skip = True
                        break
                    sub_slices.append(s_start - p)  # block-relative position of the slice
                    # sub_pos.append(0)  # new absolute position of the slice
                else:
                    rel_start = np.maximum(s_start - p, 0) if s_start is not None else 0
                    rel_stop = np.minimum((s_stop - p), sa) if s_stop is not None else sa
                    if rel_start >= rel_stop:  # slice is out of bounds, skip the block completely
                        skip = True
                        break
                    sub_slices.append(slice(rel_start, rel_stop))  # block-relative position of the slice
                    sub_pos.append(p - s_start + rel_start)  # new absolute position of the slice
            if skip:
                break

            data.append(a[*sub_slices])
            at.append(tuple(sub_pos))

        shape = tuple(int(s_stop - s_start) for s_start, s_stop, s_int in zip(start, stop, is_integer) if not s_int)
        if not shape:
            value: scalar = data[0] if data else 0.0
            return value
        return SparseArray(data, at=at, shape=shape, dtype=self.dtype)

    def roll_axis(self, count: int = -1) -> Array:
        # transpose positions
        positions = np.roll(self.positions, count, axis=0)

        # transpose the blocks themselves
        data = tuple(d.roll_axis(count) for d in self.data)

        # transpose shape
        shape = np.roll(self.shape, count)
        return SparseArray(data, at=positions, shape=shape)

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
        """Combines two sparse arrays into a new one containing the blocks of both arrays.

        If the arrays have overlapping blocks, an error is raised.
        Args:
            other: The other sparse array to add. If None, returns self. This is useful for summing a list of sparse arrays using sum() or functools.reduce().
        """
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
        slices = tuple(slice(p, p + s) if sa != 1 else slice(None) for p, s, sa in zip(pos, a.shape, args[0].shape))
        yield a, *tuple(b[slices] if isinstance(b, Array) else b for b in args[1:])


if __name__ == "__main__":
    # test the SparseArray implementation
    from wavesim.engine.numpyarray import NumpyBackend

    backend = NumpyBackend(np.float32)
    a = backend.allocate(1.0, shape=(2, 2))
    a[0, 0] = 2.0
    sparse = SparseArray(a, at=[(1, 0)], shape=(5, 4))
    print(sparse.gather())
    sliced = sparse[0:2, 0:2]
    print(sliced.gather())
    sliced2 = sparse[1, :]
    print(sliced2.gather())
    sliced3 = sparse[-1, 1:-1]
    print(sliced3.gather())
