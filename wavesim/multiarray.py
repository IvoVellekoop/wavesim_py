from abc import ABC, abstractmethod
from itertools import chain
from numbers import Number
from typing import Sequence, Iterable

import numpy as np
from copy import copy as builtin_copy
from numpy.typing import NDArray

from .array import scalar, Array, dispatch, array_like
from .index_utils import Shape, pos_to_slices, shape_like, indexing_type, slices_to_pos
from .numpyarray import NumpyArray


class _MultiArray(Array, ABC):
    def __init__(self, blocks: NDArray[Array], /, *, at: NDArray[int], shape: shape_like):
        """Construct a MultiArray from a sequence of sub-arrays.

        This constructor checks if all sub-arrays are of the same dtype
        and have the same number of dimensions.

        Args:
            blocks: An array of sub-arrays that together form the MultiArray.
            at: Array of positions for the sub-arrays. The last axis holds the coordinates.
            shape: Shape of the total array. None of the blocks may extend beyond this shape.
        """
        if blocks.shape != at.shape[:-1]:
            raise ValueError("The shape of the blocks and the position arrays must match")
        if at.shape[-1] != len(shape):
            raise ValueError("The number of dimensions in the position array must match the shape of the blocks")

        # Checks if all blocks in the MultiArray are compatible.
        # They should have the same dtype and dimensionality, and all fit within the shape of the MultiArray.
        first_block = blocks.flat[0]
        ndim = len(shape)
        dtype = first_block.dtype
        for block_index, block in np.ndenumerate(blocks):
            pos = at[block_index]
            if not isinstance(block, Array):
                raise ValueError("All sub-arrays must be of type Array")
            if block.ndim != ndim:
                raise ValueError("All sub-arrays must have the same number of dimensions")
            if block.dtype != dtype:
                raise ValueError("All sub-arrays must have the same dtype")
            if any(np.less(pos, 0)) or any(np.greater(np.add(block.shape, pos), shape)):
                raise IndexError(
                    f"Subarray is out of bounds. Subarray position {pos} and shape {block.shape}"
                    f" must be within the array bounds with shape {shape}"
                )
        super().__init__(shape=shape, dtype=dtype)
        self.blocks = blocks
        self.positions = at

    def gather(self) -> np.ndarray:
        """Combine the sub-arrays into a single array

        This is done by adding this array to a numpy zero array.
        """
        total = NumpyArray(0, shape=self.shape, dtype=self.dtype)
        mix(1.0, self, 1.0, total, out=total)
        return total.gather()

    def __iter__(self):
        return self.blocks.flat

    def transpose(
        self, axes: int | Iterable[int], to: int | Iterable[int] | None = None, ndim: int | None = None
    ) -> Array:
        # return a new array with each contained block transposed. The block and position array themselves are not transposed
        from_axes, new_axes, all_axes = self._parse_transpose(axes, to, ndim)
        transposed_blocks = np.empty_like(self.blocks)
        transposed_positions = np.empty_like(self.positions, shape=(*self.blocks.shape, len(all_axes)))
        for ndindex, block in np.ndenumerate(self.blocks):
            transposed_blocks[ndindex] = block.transpose(axes, to, ndim)
            transposed_positions[ndindex, :] = [
                self.positions[ndindex, a] if a is not Shape.broadcast else 0 for a in all_axes
            ]

        out = builtin_copy(self)
        out.blocks = transposed_blocks
        out.positions = transposed_positions
        return out

    def _slice(self, slices: tuple[slice, ...]) -> Array:
        # create a shallow copy of this _MultiArray
        out = builtin_copy(self)
        out.blocks = np.empty_like(self.blocks)
        out.positions = np.empty_like(self.positions)
        start, end = slices_to_pos(slices, self.shape)

        # remove all blocks that are completely outside the bounds (replace by None)
        # keep all blocks that are completely inside the bounds and adjust position
        # slice all blocks that are partially inside the bounds and adjust position
        for block_index, block in np.ndenumerate(self.blocks):
            block_start = self.positions[block_index]  # start of the block relative to the current array
            local_start = np.maximum(start - block_start, 0)  # start of the block relative to the sliced array
            local_end = np.minimum(end - block_start, block.shape)  # end of the block relative to the sliced array
            if np.any(local_start >= local_end):
                out.blocks[block_index] = None  # empty block
            else:
                local_slices = pos_to_slices(local_start, local_end)  # slices in local space of the block
                out.blocks[block_index] = block[local_slices]  # keeps, slices, or removes block
            out.positions[block_index, :] = block_start - start  # start of the block relative to the sliced array

        return out.simplify()

    @abstractmethod
    def simplify(self) -> Array | None:
        """Return a simplified version of the array."""
        ...


class BlockArray(_MultiArray):
    """An array consisting of multiple sub-arrays.

    The sub-arrays must be non-overlapping and cover the entire array.
    """

    def __init__(
        self,
        x: Array | array_like | None,
        /,
        *,
        boundaries: Sequence[Sequence[int]],
        shape: shape_like | None = None,
        engine=NumpyArray,
        **kwargs,
    ):
        shape = tuple(shape) if shape is not None else x.shape
        if not isinstance(x, Array):
            x = engine(x, shape=shape, **kwargs)
        elif x.shape != shape:
            raise ValueError("Shape does not match the shape of the data array")
        if len(boundaries) != x.ndim:
            raise ValueError("Number of boundary lists must match the number of dimensions of the data array")
        """
        Args:
            x: data to fill the BlockArray with. Can be another Array (which will be split into blocks, where each block is a view on the original array)
             or raw data in the form of an np.ndarray, scalar, or None (indicating the array will not be initialized)
            boundaries: list of tuples with the internal boundaries of the blocks along each dimension.
                The boundaries do not include the start (0) and end (shape) of the array.
            engine: the class to use for the sub-arrays generated from the data. Not used if `x` is an Array.
        """
        boundaries = tuple(tuple(int(b) for b in boundary) for boundary in boundaries)
        if any(np.clip(boundaries[d], 1, shape[d] - 1) != boundaries[d] for d in range(x.ndim)):
            raise ValueError("Boundaries should lie withing 0 and shape")

        # allocate an array for holding all blocks and positions
        blocks_shape = [len(b) + 1 for b in boundaries]
        blocks = np.empty(blocks_shape, dtype=object)

        # fill block by block
        positions = np.stack(np.meshgrid(*[(0, *boundaries[d], shape[d]) for d in range(x.ndim)]), axis=-1)
        for block_index in np.ndindex(blocks.shape):
            slices = pos_to_slices(positions[block_index], positions[tuple(np.add(block_index, 1))])
            blocks[block_index] = x[slices]

        positions = positions[(slice(None, -1),) * x.ndim]  # remove the last boundary
        super().__init__(blocks, shape=shape, at=positions)

    def transpose(
        self, axes: int | Iterable[int], to: int | Iterable[int] | None = None, ndim: int | None = None
    ) -> Array:
        out = super().transpose(axes, to, ndim)

        from_axes, new_axes, all_axes = self._parse_transpose(axes, to, ndim)
        out.blocks = np.expand_dims(out.blocks.transpose(from_axes), new_axes)
        out.positions = np.expand_dims(out.positions.transpose(from_axes), new_axes)  # need to handle last axis
        return out

    def simplify(self) -> Array | None:
        # remove all blocks that are None
        indices = np.flatnonzero(self.blocks != None)  # noqa
        first = np.unravel_index(indices[0], self.blocks.shape)
        last = np.unravel_index(indices[-1], self.blocks.shape)
        selection = pos_to_slices(first, np.add(last, 1))
        self.blocks = self.blocks[selection]
        self.positions = self.positions[selection]
        if self.blocks.size == 1:
            return self.blocks.flat[0]  # noqa
        if self.blocks.size == 0:
            return None
        return self


class SparseArray(_MultiArray):
    """An array consisting of multiple sub-arrays that together only cover a fraction of the volume."""

    def __init__(self, blocks: Sequence[Array] | Array, at: Sequence[shape_like] | shape_like, shape: shape_like):
        """
        Construct a SparseArray from one or more arrays.
        Args:
            blocks: Arrays holding the data to put in the array
            at: Positions of the data in the global array, one shape_like per array
            shape: shape of the global array
        """
        if isinstance(blocks, Array):
            blocks = (blocks,)
            at = (at,)

        super().__init__(blocks=np.array(blocks, dtype=object), at=np.array(at, dtype=int), shape=shape)

    def __setitem__(self, slices: indexing_type, value):
        raise NotImplementedError("SparseArray does not support setting values")

    def _slice(self, slices: tuple[slice]) -> Array:
        # convert relative slices back to absolute slices, then slice each of the blocks
        slices = tuple(slice(s.start + p, s.stop + p) for s, p in zip(slices, self.pos))
        parts = [sub[s] for sub in self.blocks if (s := sub.intersect(slices)) is not None]

        # compute the shape of the output from the slices
        sh = [(s.stop - s.start) // s.step for s in slices]
        return SparseArray(parts, shape=sh)  # 0, 2 or more parts

    def simplify(self) -> Array | None:
        # remove all blocks that are None
        mask = self.blocks != None  # noqa
        self.blocks = self.blocks[mask]
        self.positions = self.positions[mask, :]
        if self.blocks.size == 1 and all(self.positions[0, :] == 0) and self.blocks.flat[0].shape == self.shape:
            return self.blocks.flat[0]  # noqa
        if self.blocks.size == 0:
            return None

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
def mix(alpha: scalar, a: _MultiArray | Array, beta: scalar, b: _MultiArray | Array, /, *, out: _MultiArray | Array):
    """Computes out->α·a + β·b."""
    for block in a.blocks.flat:
        mix(alpha, block, beta, b[block.slices], out=out[block.slices])


@dispatch
def mix(alpha: scalar, a: _MultiArray | Array, beta: scalar, b: _MultiArray | Array, /, *, out: _MultiArray | Array):
    """Computes out->α·a + β·b."""
    for slices in blocked((a, b, out)):
        mix(alpha, a[slices], beta, b[slices], out=out[slices])


@dispatch
def lerp(a: _MultiArray | Array, b: _MultiArray | Array, weight: _MultiArray | Array, /, *, out: _MultiArray | Array):
    """Computes out->α·a + β·b."""
    for slices in blocked((a, b, weight, out)):
        lerp(a[slices], b[slices], weight[slices], out=out[slices])


@dispatch
def multiply(a: _MultiArray | Array, b: _MultiArray | Array, /, *, out: _MultiArray | Array):
    for slices in blocked((a, b, out)):
        multiply(a[slices], b[slices], out=out[slices])


@dispatch
def divide(a: _MultiArray | Array, b: _MultiArray | Array, /, *, out: _MultiArray | Array):
    for slices in blocked((a, b, out)):
        divide(a[slices], b[slices], out=out[slices])


@dispatch
def scale(alpha: scalar, a: _MultiArray | Array, offset: scalar, /, *, out: _MultiArray | Array):
    for slices in blocked((a, out)):
        scale(alpha, a[slices], offset, out=out[slices])


@dispatch
def inner_product(a: _MultiArray | Array, b: _MultiArray | Array, /) -> complex:
    inner = 0.0
    for slices in blocked((a, b)):
        inner += inner_product(a[slices], b[slices])

    # todo: optimize for a==b
    return inner.real if a is b else inner  # remove small imaginary part if present


@dispatch
def copy(value: np.ndarray, /, *, out: BlockArray):
    """Copies data from a numpy array into this Array."""
    for slices in blocked((out,)):
        copy(value[slices], out=out[slices])


@dispatch
def copy(value: Number, /, *, out: BlockArray):
    """Copies data from a numpy array into this Array."""
    for slices in blocked((out,)):
        copy(value, out=out[slices])


def blocked(args: tuple[Array, ...]) -> tuple[slice, ...]:
    """An iterator for block-wise iteration over a set of MultiArrays.

    The blocks are defined such that they are all within one subblock for all arrays, i. e. the slices do not cross a subblock boundary for any of the input arrays
    """
    try:
        array = next(a for a in args if isinstance(a, _MultiArray))
    except StopIteration:
        raise NotImplementedError(
            f"This function is not implemented for Arrays of type [{', '.join(a.__class__.__name__ for a in args)}]"
        )

    # loop over the blocks in the first MultiArray
    # if there are more MultiArrays in the argument list, these are processed recursively in the calls to mix, lerp, etc.
    for block_index, block in np.ndenumerate(array.blocks):
        pos = array.positions[block_index]
        slices = tuple(slice(p, p + s) for p, s in zip(pos, block.shape))
        yield slices
