from abc import ABC
from itertools import chain
from numbers import Number
from typing import Sequence, Iterable

import numpy as np
from numpy.typing import NDArray

from .array import scalar, Array, dispatch, Factory, array_like
from .index_utils import Shape, box, shape_like, indexing_type
from .numpyarray import NumpyArray


class _MultiArray(Array, ABC):
    def __init__(self, blocks: NDArray[Array], /, *, shape: shape_like, pos: shape_like | None = None):
        """Construct a MultiArray from a sequence of sub-arrays.

        This constructor checks if all sub-arrays are of the same dtype
        and have the same number of dimensions.

        Args:
            blocks: An array of sub-arrays that together form the MultiArray.
            shape: The shape of the MultiArray.
            pos: The position of the MultiArray. If not provided, the position is set to (0, 0, ...).
        """
        super().__init__(pos=pos, shape=shape, dtype=blocks.flat[0].dtype)
        self.blocks = self._check_blocks(blocks)

    def _check_blocks(self, new_blocks: Iterable[Array]) -> NDArray[Array]:
        """Checks if any new blocks in the MultiArray are valid

        The blocks in the MultiArray may change when the multiarray is used as an output.
        After before each change, this method is called to verify that the new blocks are valid.

        """
        new_blocks = np.array(new_blocks, dtype=object)
        for block in new_blocks.flat:
            if not isinstance(block, Array):
                raise ValueError("All sub-arrays must be of type Array")
            if block.ndim != self.ndim:
                raise ValueError("All sub-arrays must have the same number of dimensions")
            if block.dtype != self.dtype:
                raise ValueError("All sub-arrays must have the same dtype")
            if any(np.less(block.pos, self.pos)) or any(np.greater(block.end_pos, self.end_pos)):
                raise IndexError(
                    f"Subarray is out of bounds. Subarray position {block.pos} and shape {block.shape}"
                    f" must be within the array bounds with position {self.pos} and shape {self.shape}"
                )
        return new_blocks

    def gather(self) -> np.ndarray:
        """Combine the sub-arrays into a single array

        This is done by adding this array to a numpy zero array.
        """
        total = NumpyArray(0, shape=self.shape, pos=self.pos, dtype=self.dtype)
        mix(1.0, self, 1.0, total, out=total)
        return total.gather()

    def __iter__(self):
        return self.blocks.flat

    def _transpose_blocks(
        self, axes: int | Iterable[int], to: int | Iterable[int] | None, ndim: int | None
    ) -> NDArray[Array]:
        # transpose each of the contained blocks
        transposed_blocks = np.empty_like(self.blocks)
        for ndindex, block in np.ndenumerate(self.blocks):
            transposed_blocks[ndindex] = block.transpose(axes, to, ndim)
        return transposed_blocks


class BlockArray(_MultiArray):
    """An array consisting of multiple sub-arrays.

    The sub-arrays must be non-overlapping and cover the entire array.
    """

    def __init__(
        self, x: Array | NDArray[Array] | array_like, /, *, boundaries: Sequence[Sequence[int]], engine=NumpyArray
    ):
        """
        Args:
            x: data Array that is split into blocks. dtype and array class are taken from this array.
                alternatively, an array of Arrays can be provided to use already split data.
            boundaries: list of tuples with the boundaries of the blocks along each dimension.
                The boundaries must include start and end point, which are equivalent to ``pos`` and ``pos+shape``
        """
        # distinguish three types: 1. Array, 2. np.ndarray of Array, 3. raw data
        if not isinstance(x, Array) and not (isinstance(x, np.ndarray) and x.dtype == object):
            # convert raw data to Array
            x = engine(x, pos=[b[0] for b in boundaries], shape=[b[-1] - b[0] for b in boundaries])

        if len(boundaries) != x.ndim:
            raise ValueError("Number of boundary lists must match the number of dimensions of the data array")

        if isinstance(x, Array):
            # determine dimensions of the blocks array
            blocks_shape = [len(b) - 1 for b in boundaries]
            blocks = np.empty(blocks_shape, dtype=object)

            # fill block by block
            for block_index in np.ndindex(blocks.shape):
                slices = tuple(slice(b[i], b[i + 1]) for i, b in zip(block_index, boundaries))
                shape = tuple(b[i + 1] - b[i] for i, b in zip(block_index, boundaries))
                d = x[slices]
                if not d.shape.writable_to(shape):
                    raise ValueError("A block should lie inside `x` completely")
                blocks[block_index] = d

            # find total pos and shape
            pos = [b[0] for b in boundaries]
            shape = [b[-1] - b[0] for b in boundaries]
        else:  # isinstance(x, np.ndarray) and x.dtype == object:
            # block is already split. Remove edges that are None completely
            has_block = np.flatnonzero(x != None)
            if len(has_block) == 0:
                has_block = [0]
            first = np.unravel_index(has_block[0], x.shape)
            last = np.unravel_index(has_block[-1], x.shape)
            blocks: NDArray[Array] = x[box(first, np.add(last, 1))]

            # adjust start and end points of the boundaries
            pos = x[first].pos
            shape = x[last].end_pos - pos
            boundaries = [(p, *b[f + 1 : l + 1], p + s) for b, f, l, p, s in zip(boundaries, first, last, pos, shape)]

        self.boundaries = boundaries
        self.engine = engine
        super().__init__(blocks, shape=shape, pos=pos)

    def move(self, by: shape_like) -> Array:
        """Move the array by a certain amount"""
        # move subarrays
        new_blocks = np.empty_like(self.blocks)
        for ndindex, block in np.ndenumerate(self.blocks):
            new_blocks[ndindex] = block.move(by)

        # move boundaries
        boundaries = [np.add(boundary, offset) for offset, boundary in zip(by, self.boundaries)]
        return BlockArray(self.blocks, boundaries=boundaries)

    def _slice(self, slices: tuple[slice, ...]) -> Array:
        # convert relative slices back to absolute slices, then slice each of the blocks
        sliced_blocks = np.empty_like(self.blocks)
        slices = tuple(slice(s.start + p, s.stop + p) for s, p in zip(slices, self.pos))
        for ndindex, block in np.ndenumerate(self.blocks):
            sliced_blocks[ndindex] = block.intersect(slices)

        return BlockArray.simplified(sliced_blocks, boundaries=self.boundaries)  # 0, 2 or more parts

    def transpose(
        self, axes: int | Iterable[int], to: int | Iterable[int] | None = None, ndim: int | None = None
    ) -> Array:

        transposed_blocks = self._transpose_blocks(axes, to, ndim)
        from_axes, new_axes, all_axes = self._parse_transpose(axes, to, ndim)

        d = np.expand_dims(transposed_blocks.transpose(from_axes), new_axes)
        b = [self.boundaries[a] if a != Shape.broadcast else (0, Shape.broadcast) for a in all_axes]

        return BlockArray(d, boundaries=b)

    @staticmethod
    def simplified(blocks: NDArray[Array], /, *, boundaries: Sequence[Sequence[int]]) -> Array:
        """Construct a BlockArray from a np.ndarray of sub-blocks.
        If the sequence contains only one block, returns that block.
        If the sequence contains no blocks, returns None.
        """
        b = BlockArray(blocks, boundaries=boundaries)
        block_count = b.blocks.size
        if block_count == 0:
            raise IndexError("No blocks overlap with the slices")
        if block_count == 1:
            return b.blocks[(0,) * b.blocks.ndim]  # noqa  Return type is not derived correctly
        return b


def intersect_slices(a: Sequence[slice], b: Sequence[slice]) -> list[slice] | None:
    """Compute the intersection of two sets of slices.

    Returns:
        None if the slices do not intersect.
        A tuple of slices if the slices intersect.

    """
    slices = []
    for s1, s2 in zip(a, b):
        start = max(s1.start, s2.start)
        stop = min(s1.stop, s2.stop)
        if (s1.step or 1) != 1 or (s2.step or 1) != 1:
            raise NotImplementedError("Slices with step != 1 are not supported")
        if start >= stop:
            return None
        slices.append(slice(start, stop, s1.step))
    return slices


class SparseArray(_MultiArray):
    """An array consisting of multiple sub-arrays that together only cover a fraction of the volume."""

    def __init__(self, blocks: Sequence[Array], shape: shape_like, *, pos: shape_like | None = None):
        super().__init__(np.array(blocks, dtype=object), shape=shape, pos=pos)

    def __setitem__(self, slices: indexing_type, value):
        raise NotImplementedError("SparseArray does not support setting values")

    def _slice(self, slices: tuple[slice]) -> Array:
        # convert relative slices back to absolute slices, then slice each of the blocks
        slices = tuple(slice(s.start + p, s.stop + p) for s, p in zip(slices, self.pos))
        parts = [sub[s] for sub in self.blocks if (s := sub.intersect(slices)) is not None]

        # compute the shape of the output from the slices
        sh = [(s.stop - s.start) // s.step for s in slices]
        return SparseArray(parts, shape=sh)  # 0, 2 or more parts

    def move(self, by: shape_like) -> Array:
        """Move the array by a certain amount"""
        # move subarrays
        new_blocks = np.empty_like(self.blocks)
        for ndindex, block in np.ndenumerate(self.blocks):
            new_blocks[ndindex] = block.move(by)

        return SparseArray(new_blocks, shape=self.shape, pos=self.pos + by)

    def transpose(
        self, axes: int | Iterable[int], to: int | Iterable[int] | None = None, ndim: int | None = None
    ) -> Array:
        transposed_blocks = self._transpose_blocks(axes, to, ndim)
        _, _, all_axes = self._parse_transpose(axes, to, ndim)

        p = [self.pos[a] if a != Shape.broadcast else Shape.broadcast for a in all_axes]
        s = [self.shape[a] if a != Shape.broadcast else Shape.broadcast for a in all_axes]
        return SparseArray(transposed_blocks, pos=p, shape=s)

    @staticmethod
    def point(at: shape_like, shape: shape_like, value: scalar = 1.0, array_class=NumpyArray) -> Array:
        """Construct a SparseArray with a single point at the given position."""
        return SparseArray([array_class(value, shape=(1,) * len(shape), pos=at)], shape=shape)


@dispatch
def mix(alpha: scalar, a: SparseArray, beta: scalar, b: SparseArray, /, *, out: SparseArray):
    """Computes out->α·a + β·b."""
    if alpha != 1.0 or beta != 1.0:
        raise ValueError("SparseArray cannot be used as output in this operation")
    out.blocks = out._check_blocks(tuple(chain(a, b)))


@dispatch
def mix(alpha: scalar, a: _MultiArray, beta: scalar, b: Array, /, *, out: Array):
    """Computes out->α·a + β·b."""
    for block in a.blocks.flat:
        mix(alpha, block, beta, b[block.slices], out=out[block.slices])


@dispatch
def mix(alpha: scalar, a: Array, beta: scalar, b: Array, /, *, out: BlockArray):
    """Computes out->α·a + β·b."""
    for block in out.blocks.flat:
        mix(alpha, a[block.slices], beta, b[block.slices], out=out)


@dispatch
def lerp(a: _MultiArray, b: Array, weight: Array, /, *, out: Array):
    """Computes out->α·a + β·b."""
    for block in a.blocks.flat:
        lerp(block, b[block.slices], weight[block.slices], out=out[block.slices])


@dispatch
def multiply(a: _MultiArray, b: Array, /, *, out: Array):
    for block in a.blocks.flat:
        multiply(block, b[block.slices], out=out[block.slices])


@dispatch
def scale(alpha: scalar, a: _MultiArray, offset: scalar, /, *, out: Array):
    for block in a.blocks.flat:
        scale(alpha, block, offset, out=out[block.slices])


@dispatch
def inner_product(a: _MultiArray, b: Array, /) -> complex:
    inner = 0.0
    for block in a.blocks.flat:
        inner += inner_product(block, b[block.slices])

    # todo: optimize for a==b
    return inner.real if a is b else inner  # remove small imaginary part if present


@dispatch
def copy(value: np.ndarray, /, *, out: BlockArray):
    """Copies data from a numpy array into this Array."""
    for block in out.blocks.flat:
        copy(value[block.slices], out=block)


@dispatch
def copy(value: Number, /, *, out: BlockArray):
    """Copies data from a numpy array into this Array."""
    for block in out.blocks.flat:
        copy(value, out=block)
