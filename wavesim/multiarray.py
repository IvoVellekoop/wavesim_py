from abc import ABC, abstractmethod
from itertools import chain
from numbers import Number
from typing import Sequence, Iterable

import numpy as np
from copy import copy as builtin_copy
from numpy.typing import NDArray

from .array import scalar, Array, dispatch, array_like, add, new_like
from .constantarray import ConstantArray
from .index_utils import Shape, pos_to_slices, shape_like, slices_to_pos
from .numpyarray import NumpyArray


# class _MultiArray(Array, ABC):
#     def __init__(self, blocks: NDArray[Array], /, *, at: NDArray[int], shape: shape_like):
#         """Construct a MultiArray from a sequence of sub-arrays.
#
#         This constructor checks if all sub-arrays are of the same dtype
#         and have the same number of dimensions.
#
#         Args:
#             blocks: An array of sub-arrays that together form the MultiArray.
#             at: Array of positions for the sub-arrays. The last axis holds the coordinates.
#             shape: Shape of the total array. None of the blocks may extend beyond this shape.
#         """
#         if blocks.shape != at.shape[:-1]:
#             raise ValueError("The shape of the blocks and the position arrays must match")
#         if at.shape[-1] != len(shape):
#             raise ValueError("The number of dimensions in the position array must match the shape of the blocks")
#
#         super().__init__(shape=shape, dtype=dtype)
#         self.blocks = blocks
#         self.positions = at


class BlockArray(Array):
    """An array consisting of a regular grid of sub-arrays (blocks).

    The blocks must be non-overlapping and cover the entire array.
    """

    @property
    def is_full(self):
        return np.all(b.is_full for b in self)

    def __init__(
        self,
        data: array_like | Array | NDArray[Array] | None,
        /,
        *,
        boundaries: Sequence[Sequence[int]],
        shape: shape_like | None = None,
        engine=NumpyArray,
        **kwargs,
    ):
        """Constructs a new Blockarray.

        There are three ways to construct a BlockArray:
        1. From raw data: data is a numpy array, scalar, or None.
        2. From an Array: data is an Array object.
        3. From a regular array of Arrays (i.e. data is already split).

        In cases 1 and 2, the data is split into blocks according to the boundaries.
        In case 3, the boundaries are used to check if the blocks are correctly aligned.

        Args:
            data: data to fill the BlockArray with. Can be another Array (which will be split into blocks, where each block is a view on the original array)
             or raw data in the form of an np.ndarray, scalar, or None (indicating the array will not be initialized)
            boundaries: list of tuples with the internal boundaries of the blocks along each dimension.
                The boundaries do not include the start (0) and end (shape) of the array.
            engine: the class to use for the sub-arrays generated from the data. Not used if `x` is an Array.
        """
        if isinstance(data, np.ndarray) and isinstance(data.flat[0], Array):
            boundaries_, shape_, dtype = BlockArray._verify_pre_split_data(data)
            if boundaries is not None and boundaries != boundaries_:
                raise ValueError("The provided boundaries do not match the block structure of the data")
            if shape is not None and shape != shape_:
                raise ValueError("The provided shape does not match the block structure of the data")
            shape = shape_
            self.blocks = data
            self.boundaries = boundaries_
        else:
            if not isinstance(data, Array):
                data = engine(data, shape=shape, **kwargs)
            dtype = data.dtype
            shape = data.shape
            self.blocks = BlockArray._partition(data, boundaries, shape)
            self.boundaries = boundaries
        super().__init__(shape=shape, dtype=dtype)

    def gather(self) -> np.ndarray:
        """Combine the sub-arrays into a single array

        This is done by adding this array to a numpy zero array.
        """
        total = NumpyArray(0, shape=self.shape, dtype=self.dtype)
        add(self, total, out=total)
        return total.gather()

    def __iter__(self) -> Iterable[Array]:
        return self.blocks.flat

    def transpose(
        self, axes: int | Iterable[int], to: int | Iterable[int] | None = None, ndim: int | None = None
    ) -> Array:
        # return a new array with each contained block transposed. The block and position array themselves are not transposed
        from_axes, new_axes, all_axes = self._parse_transpose(axes, to, ndim)

        blocks = np.expand_dims(self.blocks.transpose(from_axes), new_axes)
        s = [self.shape[a] if a != Shape.broadcast else 1 for a in all_axes]
        b = [self.boundaries[a] if a != Shape.broadcast else () for a in all_axes]
        for block_index in np.ndindex(blocks.shape):
            blocks[block_index] = blocks[block_index].transpose(axes, to, ndim)

        return new_like(self, blocks=blocks, boundaries=b, shape=s)

    def _slice(self, slices: tuple[slice, ...]) -> Array:
        # remove all blocks that are completely outside the bounds (replace by None)
        # keep all blocks that are completely inside the bounds and adjust position
        # slice all blocks that are partially inside the bounds and adjust position
        blocks = self.blocks.copy()
        for d in range(self.ndim):
            b = [0, *self.boundaries[d], self.shape[d]]
            deleted = 0
            for i in range(self.blocks.shape[d]):
                if isinstance(slices[d], slice):
                    start = slices[d].start
                    stop = slices[d].stop
                    if start >= b[i + 1] or stop <= b[i]:
                        blocks = np.delete(blocks, i - deleted, axis=d)
                        deleted += 1
                    elif start > b[i] or stop < b[i + 1]:
                        slice_selection = (slice(None),) * d + (slice(start - b[i], stop - b[i]),)
                        block_slice = blocks[(slice(None),) * d + (i - deleted,)]
                        for idx in np.ndindex(block_slice.shape):
                            block_slice[idx] = block_slice[idx][slice_selection]
                else:  # int index
                    s = slices[d]
                    if s >= b[i + 1] or s < b[i]:
                        blocks = np.delete(blocks, i - deleted, axis=d)
                        deleted += 1
                    else:
                        slice_selection = (slice(None),) * d + (s - b[i],)
                        block_slice = blocks[(slice(None),) * d + (i - deleted,)]
                        for idx in np.ndindex(block_slice.shape):
                            block_slice[idx] = block_slice[idx][slice_selection]

        if blocks.size == 1:
            return blocks.flat[0]
        return new_like(self, blocks=blocks, boundaries=None)

    @staticmethod
    def _verify_pre_split_data(blocks: np.ndarray) -> tuple[Sequence[Sequence[int]], shape_like, np.dtype]:
        """Computes boundaries and shape for the pre-split array.

        Also verifies that all blocks have the same dimensionality, data type, and that all blocks form a regular grid
        """
        ndim = blocks.ndim
        dtype = blocks.flat[0].dtype

        # get the shapes for all blocks
        shapes = np.empty((*blocks.shape, ndim), dtype=int)
        for block_index, block in np.ndenumerate(blocks):
            shapes[block_index] = block.shape
            if block.dtype != dtype:
                raise ValueError(
                    f"Blocks must all have the same dtype {dtype}, found block at {block_index} with dtype {block.dtype}"
                )
            if block.ndim != ndim:
                raise ValueError(
                    f"Blocks must all have the same number of dimensions {ndim}, found block at {block_index} with {block.ndim} dimensions"
                )

        # verifty that along dimension 'd', the blocks are aligned with the boundaries
        boundaries = list(((0,),) * ndim)
        for d in range(ndim):
            std = np.std(shapes, axis=d)
            std[..., d] = 0.0
            if np.any(std):
                raise ValueError("Block shapes are not aligned with the boundaries")

            shape_along_dim = shapes[(0,) * d + (slice(None),) + (0,) * (ndim - d - 1), d]
            boundaries[d] = np.cumsum(shape_along_dim)

        return tuple(b[:-1] for b in boundaries), tuple(b[-1] for b in boundaries), dtype

    @staticmethod
    def _partition(data: Array, boundaries: Sequence[Sequence[int]], shape: shape_like) -> np.ndarray:
        """Partition the data into blocks according to the boundaries."""
        blocks_shape = [len(b) + 1 for b in boundaries]
        blocks = np.empty(blocks_shape, dtype=object)

        # fill block by block
        boundaries = [(0, *b, s) for b, s in zip(boundaries, shape)]
        for block_index in np.ndindex(blocks.shape):
            lpos = [b[i] for b, i in zip(boundaries, block_index)]
            rpos = [b[i + 1] for b, i in zip(boundaries, block_index)]
            slices = pos_to_slices(lpos, rpos)
            blocks[block_index] = data[slices]

        return blocks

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


@dispatch
def mix(alpha: scalar, a: BlockArray | Array, beta: scalar, b: BlockArray | Array, /, *, out: BlockArray | Array):
    """Computes out->α·a + β·b."""
    for slices in blocked((a, b, out)):
        print(slices)
        mix(alpha, a[slices], beta, b[slices], out=out[slices])


@dispatch
def lerp(a: BlockArray | Array, b: BlockArray | Array, weight: BlockArray | Array, /, *, out: BlockArray | Array):
    """Computes out->α·a + β·b."""
    for slices in blocked((a, b, weight, out)):
        lerp(a[slices], b[slices], weight[slices], out=out[slices])


@dispatch
def multiply(a: BlockArray | Array, b: BlockArray | Array, /, *, out: BlockArray | Array):
    for slices in blocked((a, b, out)):
        multiply(a[slices], b[slices], out=out[slices])


@dispatch
def divide(a: BlockArray | Array, b: BlockArray | Array, /, *, out: BlockArray | Array):
    for slices in blocked((a, b, out)):
        divide(a[slices], b[slices], out=out[slices])


@dispatch
def scale(alpha: scalar, a: BlockArray | Array, offset: scalar, /, *, out: BlockArray | Array):
    for slices in blocked((a, out)):
        scale(alpha, a[slices], offset, out=out[slices])


@dispatch
def inner_product(a: BlockArray | Array, b: BlockArray | Array, /) -> complex:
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
    """An iterator for block-wise iteration over a set of BlockArrays.

    The blocks are defined such that they are all within one subblock for all arrays, i. e. the slices do not cross a subblock boundary for any of the input arrays
    """
    arrays = [a for a in args if isinstance(a, BlockArray)]
    ndim = len(arrays[0].boundaries)
    positions = [set(b) for b in arrays[0].boundaries]
    for d in range(ndim):
        positions[d].add(0)
        positions[d].add(arrays[0].shape[d])
        for a in arrays[1:]:
            positions[d].update(a.boundaries[d])

    positions = [tuple(sorted(p)) for p in positions]
    subblock_count = tuple(len(p) - 1 for p in positions)
    for subblock_index in np.ndindex(subblock_count):
        slices = pos_to_slices(
            [positions[d][subblock_index[d]] for d in range(ndim)],
            [positions[d][subblock_index[d] + 1] for d in range(ndim)],
        )
        yield slices
