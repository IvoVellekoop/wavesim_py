from typing import Sequence, Iterable
import numpy as np
from numpy.typing import NDArray

from .array import scalar, Array, dispatch, array_like, add, new_like, clone
from .index_utils import pos_to_slices, shape_like, ax_
from .numpyarray import NumpyArray


class BlockArray(Array):
    """An array consisting of a regular grid of sub-arrays (blocks).

    The blocks must be non-overlapping and cover the entire array.
    """

    @property
    def is_full(self):
        return all(b.is_full for b in self)

    def __init__(
        self,
        data: array_like | Array | NDArray[Array] | None,
        /,
        *,
        copy: bool = False,
        boundaries: Sequence[Sequence[int]] | None = None,
        shape: shape_like | None = None,
        engine=NumpyArray,
        **kwargs,
    ):
        """Constructs a new BlockArray.

        There are three ways to construct a BlockArray:
        1. From raw data: data is a numpy array, scalar, or None.
        2. From an Array: data is an Array object.
        3. From a regular array of Arrays (i.e. data is already split).

        In cases 1 and 2, the data is split into blocks according to the boundaries.
        In case 3, the boundaries are used to check if the blocks are correctly aligned.

        Args:
            data: data to fill the BlockArray with. Can be another Array (which will be split into blocks,
             where each block is a view on the original array)
             or raw data in the form of a np.ndarray, scalar, or None (indicating the array will not be initialized)
            copy: if True, the data is copied into the new array.
                If False and the data is in the correct format, the data array is stored directly.
                This value is ignored scalar input data.
            boundaries: list of tuples with the internal boundaries of the blocks along each dimension.
                The boundaries do not include the start (0) and end (shape) of the array.
                If `data` is a pre-split array, the boundaries are ignored.
            shape: the shape of the array. If `data` is a pre-split array, or an Array, shape is ignored.
            engine: the class to use for the sub-arrays generated from the data. Not used if `x` is an Array.
        """
        if isinstance(data, np.ndarray) and isinstance(data.flat[0], Array):
            # data is already split. Ignore shape and boundaries (derive from the data)
            self.boundaries, shape, dtype = BlockArray._verify_pre_split_data(data)
            self.blocks = data if not copy else block_map(data, lambda x: clone(x))
        else:
            # data is not split. Make sure it is an Array (this will use 'shape' if data is a scalar)
            # then partition the data according to the boundaries
            if not isinstance(data, Array):
                data = engine(data, shape=shape, copy=copy, **kwargs)
            dtype = data.dtype
            shape = data.shape
            self.blocks = BlockArray._partition(data, boundaries, copy=copy)
            self.boundaries = boundaries
        super().__init__(shape=shape, dtype=dtype, boundaries=boundaries)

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
        self, axes: int | Sequence[int | None], *, to: int | Sequence[int] | None = None, ndim: int | None = None
    ) -> Array:
        # return a new array with each contained block transposed.
        # The block and position array themselves are not transposed
        from_axes, new_axes, shape = self._parse_transpose(axes, to, ndim)

        blocks = np.expand_dims(self.blocks.copy().transpose(from_axes), new_axes)
        for block_index in np.ndindex(blocks.shape):
            blocks[block_index] = blocks[block_index].transpose(axes, to=to, ndim=ndim)

        return new_like(self, data=blocks, copy=False, boundaries=None, shape=None)

    def _slice(self, slices: tuple[slice, ...]) -> Array:
        # remove all blocks that are completely outside the bounds
        # keep all blocks that are completely inside the bounds and adjust position
        # slice all blocks that are partially inside the bounds and adjust position
        blocks = self.blocks.copy()
        for d in range(self.ndim):
            b = [0, *self.boundaries[d], self.shape[d]]
            s = slices[d]

            # remove blocks that are completely outside the bounds
            keep = np.nonzero(np.logical_and(s.start < b[1:], s.stop > b[:-1]))[0]
            if len(keep) == 0:
                # this happens if we select a zero-sized slice directly at the edge of a block
                # in this case, select a zero slice from the block directly before the start==stop index
                # Unless start==stop==0, in which case we select the first block.
                if s.start != s.stop:
                    raise IndexError()
                keep = 0 if s.start == 0 else (np.searchsorted(b, s.start) - 1)
                keep = (keep, keep)

            blocks = blocks[keep[0] : keep[-1] + 1, ...]
            b = b[keep[0] : keep[-1] + 2]

            # clip blocks that are partially inside the bounds
            if s.start > b[0] or s.stop < b[1]:  # clip first block
                part_start = s.start - b[0]
                part_end = np.minimum(s.stop, b[1]) - b[0]
                for i in np.ndindex(blocks.shape[1:]):
                    blocks[0, *i] = blocks[0, *i][ax_(d)[part_start:part_end]]
            if len(b) > 2 and s.stop < b[-1]:  # clip last block (should not also be the first (and only) block)
                part_start = 0
                part_end = s.stop - b[-2]
                for i in np.ndindex(blocks.shape[1:]):
                    blocks[-1, *i] = blocks[-1, *i][ax_(d)[part_start:part_end]]

            # proceed to the next dimension
            blocks = np.moveaxis(blocks, 0, -1)

        if blocks.size == 1:
            return blocks.flat[0]
        return new_like(self, blocks, copy=False, boundaries=None)

    @staticmethod
    def _verify_pre_split_data(blocks: np.ndarray) -> tuple[tuple[tuple[int, ...], ...], tuple[int, ...], np.dtype]:
        """Computes boundaries and shape for the pre-split array.

        Also verifies that all blocks have the same dimensionality, data type, and that all blocks form a regular grid
        Returns internal boundaries, shape and dtype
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

        # verify that along dimension 'd', the blocks are aligned with the boundaries
        boundaries = []
        for d in range(ndim):
            std = np.std(shapes, axis=d)
            std[..., d] = 0.0
            if np.any(std):
                raise ValueError("Block shapes are not aligned with the boundaries")

            shape_along_dim = shapes[*((0,) * d + (slice(None),) + (0,) * (ndim - d - 1)), d]
            boundaries.append(tuple(int(b) for b in np.cumsum(shape_along_dim)))

        return tuple(b[:-1] for b in boundaries), tuple(b[-1] for b in boundaries), dtype

    @staticmethod
    def _partition(data: Array, boundaries: Sequence[Sequence[int]], copy: bool) -> np.ndarray:
        """Partition the data into blocks according to the boundaries."""
        if data.ndim != len(boundaries):
            raise ValueError("Number of boundaries must match the number of dimensions of the data")
        blocks_shape = [len(b) + 1 for b in boundaries]
        blocks = np.empty(blocks_shape, dtype=object)

        # fill block by block
        boundaries = [(0, *b, s) for b, s in zip(boundaries, data.shape)]
        for block_index in np.ndindex(blocks.shape):
            lpos = [b[i] for b, i in zip(boundaries, block_index)]
            rpos = [b[i + 1] for b, i in zip(boundaries, block_index)]
            if rpos <= lpos:
                raise ValueError(f"Invalid block boundaries {lpos} -> {rpos} for shape {data.shape}")
            slices = pos_to_slices(lpos, rpos)
            blocks[block_index] = data[slices] if not copy else clone(data[slices])

        return blocks


@dispatch
def mix(
    alpha: scalar,
    a: BlockArray | Array | scalar,
    beta: scalar,
    b: BlockArray | Array | scalar,
    /,
    *,
    out: BlockArray | Array,
):
    """Computes out->α·a + β·b."""
    for a_, b_, out_ in blocked((a, b, out)):
        mix(alpha, a_, beta, b_, out=out_)


@dispatch
def lerp(
    a: BlockArray | Array | scalar,
    b: BlockArray | Array,
    weight: BlockArray | Array | scalar,
    /,
    *,
    out: BlockArray | Array,
):
    """Computes out = (1-weight)·a + weight·b = a + weight · (b-a)"""
    for a_, b_, w_, out_ in blocked((a, b, weight, out)):
        lerp(a_, b_, w_, out=out_)


@dispatch
def multiply(a: BlockArray | Array | scalar, b: BlockArray | Array | scalar, /, *, out: BlockArray | Array):
    for a_, b_, out_ in blocked((a, b, out)):
        multiply(a_, b_, out=out_)


@dispatch
def divide(a: BlockArray | Array | scalar, b: BlockArray | Array | scalar, /, *, out: BlockArray | Array):
    for a_, b_, out_ in blocked((a, b, out)):
        divide(a_, b_, out=out_)


@dispatch
def scale(alpha: scalar, a: BlockArray | Array | scalar, offset: scalar, /, *, out: BlockArray | Array):
    for a_, out_ in blocked((a, out)):
        scale(alpha, a_, offset, out=out_)


@dispatch
def inner_product(a: BlockArray | Array | scalar, b: BlockArray | Array | scalar, /) -> complex:
    inner = 0.0
    for a_, b_ in blocked((a, b)):
        inner += inner_product(a_, b_)

    # todo: optimize for a==b
    return inner.real if a is b else inner  # remove small imaginary part if present


@dispatch
def copy(value: np.ndarray, /, *, out: BlockArray):
    """Copies data from a numpy array into this Array."""
    value = BlockArray(NumpyArray(value), boundaries=out.boundaries)
    for value_, out_ in blocked((value, out)):
        copy(value_, out=out_)


@dispatch
def copy(value: scalar, /, *, out: BlockArray):
    """Copies data from a numpy array into this Array."""
    for (out_,) in blocked((out,)):
        copy(value, out=out_)


@dispatch
def fft(x: BlockArray, /, *, axes: tuple[int, ...], out: BlockArray):
    # todo: this gives a different result than fft(x, out=out) for a single block
    #    the user should be aware of this, so perhaps implicitly performing the fft
    #    over the blocks is not the best choice. Perhaps include an option when creating the BlockArray?
    for x_, out_ in blocked((x, out)):
        fft(x_, axes=axes, out=out_)


@dispatch
def ifft(x: BlockArray, /, *, axes: tuple[int, ...], out: BlockArray):
    for x_, out_ in blocked((x, out)):
        ifft(x_, axes=axes, out=out_)


@dispatch
def matmul(matrix: Array, x: BlockArray, /, *, axis: int, out: BlockArray):
    if isinstance(matrix, BlockArray) or not matrix.is_full:
        raise NotImplementedError("Matrix must be a full array")
    for x_, out_ in blocked((x, out)):
        matmul(matrix, x_, axis=axis, out=out_)


def blocked(args: tuple[Array, ...]) -> tuple[Array | scalar, ...]:
    """An iterator for block-wise iteration over a set of BlockArrays.

    The blocks are defined such that they are all within one subblock for all arrays,
    i.e. the slices do not cross a subblock boundary for any of the input arrays
    """
    arrays = [a for a in args if isinstance(a, BlockArray)]
    ndim = len(arrays[0].boundaries)

    # determine the split points along all axes
    positions = []
    for d in range(ndim):
        p = {0}  # 0 is always a split point
        for a in arrays:
            p.update(a.boundaries[d])  # all internal boundaries are split points
            if a.shape[d] != 1:  # the end of the array is a split point if the axis is not of length 1 (broadcast)
                p.add(a.shape[d])
        if len(p) == 1:  # no split points or end points found, this means all axes are broadcast (all length 1)
            p.add(np.max([a.shape[d] for a in args if isinstance(a, Array)]))
        positions.append(tuple(sorted(p)))

    # iterate over all subblocks, return respective slices for each input
    subblock_count = tuple(len(p) - 1 for p in positions)
    for subblock_index in np.ndindex(subblock_count):
        slices = pos_to_slices(
            [positions[d][subblock_index[d]] for d in range(ndim)],
            [positions[d][subblock_index[d] + 1] for d in range(ndim)],
        )
        yield tuple(a[slices] if isinstance(a, Array) else a for a in args)


def block_map(x: Array | NDArray[Array], func: callable) -> np.ndarray:
    """Map a function over all blocks of a BlockArray
    Args:
        x: The BlockArray. An Array is treated as a blockarray of size 1
        func: The function to apply to each block
    Returns:
        np.ndarray of objects with the results.
    """
    if isinstance(x, Array) and not isinstance(x, BlockArray):
        return np.array(func(x), dtype=object).reshape((1,) * x.ndim)

    x = x.blocks if isinstance(x, BlockArray) else x
    blocks = np.empty_like(x, dtype=object)
    for idx, block in np.ndenumerate(x):
        blocks[idx] = func(block)

    return blocks


def block_shape(x: Array) -> tuple[int, ...]:
    """Returns the number of blocks in each dimension of the BlockArray

    Args:
        x: The BlockArray. An Array is treated as a blockarray of size 1
    Returns:
        tuple with the number of blocks in each dimension
    """
    if isinstance(x, BlockArray):
        return x.blocks.shape
    else:
        return (1,) * x.ndim
