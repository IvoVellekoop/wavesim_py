from typing import Any, Callable, Sequence, Iterable, Generator, SupportsIndex, TypeVarTuple, overload

import numpy as np
from numpy.typing import NDArray

from wavesim.engine.array import scalar, Array
from wavesim.engine.index_utils import slices_to_pos
from wavesim.engine.numpyarray import NumpyArray
from wavesim.engine.sparsearray import SparseArray


class BlockArray(Array):
    """An array consisting of a regular grid of subarrays (blocks).

    The blocks must be non-overlapping and cover the entire array.
    """

    @property
    def is_full(self):
        return all(b.is_full for b in self.blocks.flat)  # type: ignore

    def __init__(self, x: Array | NDArray[np.generic], /, *, boundaries: Sequence[Sequence[int]] | None = None):
        """Construct a new BlockArray (a partitioned array).

        There are two ways to construct a BlockArray:
            1. From an Array object. x: Array. The array is split according to the provided boundaries
                unless specified explicitly. shape is always taken from the array, the input argument is ignored.
                either boundaries or n_domains should be specified.
            2. From an ndarray of Arrays. x: NDArray[Array]. The dtype, and factories are taken from the Arrays.
                boundaries and n_domains are ignored (boundaries are taken from the Arrays).
                factories must be specified.

        Returns the subarrays as a BlockArray. No copies are performed: the BlockArray contains a view of the original data

        Args:
            x: The Array to split, None, or a scalar to fill the new array with, or an ndarray of Arrays for
                pre-split data.
            boundaries: The internal boundaries along which to split the array, specified as a sequence of integers for
                each dimension. Ignored for pre-split data or when ``n_domains`` is specified.
        """
        if isinstance(x, Array):
            # existing array (case 1)
            shape = x.shape
            dtype = x.dtype
            if boundaries is None:
                raise ValueError("Boundaries must be specified when constructing a BlockArray from an Array")

            # Partition the data into blocks according to the boundaries.
            boundaries_ex = tuple(((0,) + tuple(b) + (size,)) for b, size in zip(boundaries, x.shape))
            self.blocks = np.empty([len(b) + 1 for b in boundaries], dtype=object)
            self.boundaries = boundaries
            for idx in np.ndindex(self.blocks.shape):
                slices = [slice(b[i], b[i + 1]) for b, i in zip(boundaries_ex, idx)]
                self.blocks[idx] = x[*slices]

        elif isinstance(x, np.ndarray) and x.dtype == object:
            # pre-split data (case 2)
            self.boundaries, shape, dtype = BlockArray._verify_pre_split_data(x)
            self.blocks = x
        else:
            raise ValueError("x must be an Array or an ndarray of Arrays with dtype=object")
        super().__init__(shape=shape, dtype=dtype)

    def gather(self) -> NDArray[np.number]:
        """Combine the subarrays into a single array

        This is done by adding this array to a numpy zero array.
        """
        total = NumpyArray(None, shape=self.shape, dtype=self.dtype)
        for block, out in blocked(self, total):
            out.copy_from(block.gather())
        return total.gather()

    def copy_from(self, source):
        """Copies data from another Array, numpy array or scalar into this BlockArray."""
        if isinstance(source, np.ndarray):
            source = NumpyArray(source, copy=False)

        for block, value_ in blocked(self, source):
            block.copy_from(value_)

    def copy_to(self, out: Array):
        """Copies data from this BlockArray into another Array."""
        for block, out_ in blocked(self, out):
            out_.copy_from(block)

    def inner_product(self, other: Array) -> complex:
        inner = 0.0
        for a_, b_ in blocked(self, other):
            inner += a_.inner_product(b_)

        # remove small imaginary part if present
        return complex(inner.real if other is self else inner)

    def mix(
        self,
        alpha: Array | scalar,
        beta: Array | scalar,
        b: Array | scalar,
        /,
        *,
        out: Array,
    ):
        """Computes out->α·a + β·b."""
        for a_, b_, out_ in blocked(self, b, out):
            a_.mix(alpha, beta, b_, out=out_)

    def add(self, b: Array | scalar, /, *, out: Array):
        """Computes out->a + b."""
        for a_, b_, out_ in blocked(self, b, out):
            a_.add(b_, out=out_)

    def subtract(self, b: Array | scalar, /, *, out: Array):
        """Computes out->a - b."""
        for a_, b_, out_ in blocked(self, b, out):
            a_.subtract(b_, out=out_)

    def lerp(self, b: Array, weight: Array | scalar, /, *, out: Array):
        """Computes out = (1-weight)·self + weight·b = a + weight · (b-a)"""
        for a_, b_, w_, out_ in blocked(self, b, weight, out):
            a_.lerp(b_, w_, out=out_)

    def multiply(self, b: "BlockArray | Array | scalar", /, *, out: "BlockArray | Array"):
        for a_, b_, out_ in blocked(self, b, out):
            a_.multiply(b_, out=out_)

    def divide(self, b: Array | scalar, /, *, out: Array):
        for a_, b_, out_ in blocked(self, b, out):
            a_.divide(b_, out=out_)

    def matmul(self, matrix: Array, /, *, axis: int, out: Array):
        if isinstance(matrix, BlockArray) or not matrix.is_full:
            raise NotImplementedError("Matrix must be a full array")
        for x_, out_ in blocked(self, out):
            x_.matmul(matrix, axis=axis, out=out_)

    def __iter__(self) -> Iterable[Array]:
        return self.blocks.flat  # type: ignore

    def roll_axis(self, count: int = -1, ndim: int | None = None) -> Array:
        # transpose block structure
        blocks = self.blocks.copy()
        if ndim is not None:
            # add new axes at the start of the block array
            blocks = np.expand_dims(blocks, tuple(range(ndim - blocks.ndim)))
        for _ in range(count % blocks.ndim):
            blocks = np.moveaxis(blocks, -1, 0)  # take last axis and prepend to the beginning

        # transpose the blocks themselves
        for idx in np.ndindex(blocks.shape):
            blocks[idx] = blocks[idx].roll_axis(count, ndim=ndim)  # type: ignore

        return BlockArray(blocks)

    def transpose(self, axes: int | Sequence[int]) -> Array:
        new_blocks = block_map(self.blocks, lambda x: x.transpose(axes)).transpose(axes)
        return BlockArray(new_blocks)

    @overload
    def __getitem__(self, key: SupportsIndex | tuple[SupportsIndex, ...]) -> scalar: ...

    @overload
    def __getitem__(
        self,
        key: slice | SupportsIndex | tuple[slice | SupportsIndex, ...],
    ) -> "Array": ...

    def __getitem__(self, key):
        """Get a slice of the array.

        The slice indices are numpy-style. Ellipsis is not supported
        """
        blocks = self.blocks.copy()
        start, stop, is_integer = slices_to_pos(key, shape=self.shape)
        shape = tuple(int(s_stop - s_start) for s_start, s_stop, s_int in zip(start, stop, is_integer) if not s_int)
        # if the number of slices is less than the number of dimensions, we need to add the remaining dimensions
        shape = shape + self.shape[len(shape) :]
        if shape and np.prod(shape) == 0:
            # empty slice
            return SparseArray([], at=[], shape=shape, dtype=self.dtype)

        removed_axes_count = 0
        for d in range(len(start)):
            s_start = start[d]
            s_stop = stop[d]
            s_is_integer = is_integer[d]
            # get the block boundaries along this dimension, including the start and end of the array
            # todo: store precomputed boundaries_ex in the BlockArray to avoid recomputing them for every slice
            b = np.array([0, *self.boundaries[d], self.shape[d]])

            # find which blocks (and boundaries) to keep
            # remove blocks and boundaries that are completely outside the bounds
            keep = np.logical_and(s_start < b[1:], s_stop > b[:-1])
            if sum(keep) == 0:
                keep[0] = True  # keep at least one block to avoid empty block array (which is not supported)
                s_start = 0
                s_stop = 0
            blocks = blocks[keep]
            b = (b[:-1][keep][0], *b[1:][keep])

            # clip blocks that are partially inside the bounds
            if s_is_integer:
                # remove the block dimension since we are slicing an integer index
                blocks = blocks[0]
                part = int(s_start - b[0])
                for i in np.ndindex(blocks.shape):
                    blocks[*i] = blocks[*i].slice_along_axis(d - removed_axes_count, part)
                removed_axes_count += 1
                continue  # skip the roll axis

            elif s_start > b[0] or s_stop < b[1]:  # clip first block
                part_start = s_start - b[0]
                part_end = np.minimum(s_stop, b[1]) - b[0]
                part = slice(part_start, part_end)
                for i in np.ndindex(blocks.shape[1:]):
                    blocks[0, *i] = blocks[0, *i].slice_along_axis(d - removed_axes_count, part)
            if len(b) > 2 and s_stop < b[-1]:  # clip last block (should not also be the first (and only) block)
                part_end = s_stop - b[-2]
                part = slice(0, part_end)
                for i in np.ndindex(blocks.shape[1:]):
                    blocks[-1, *i] = blocks[-1, *i].slice_along_axis(d - removed_axes_count, part)

            # proceed to the next dimension
            blocks = np.moveaxis(blocks, 0, -1)

        # todo: construct BlockArray directly using known boundaries and shape
        if not shape:
            # selecting a single element, return a scalar
            value: scalar = blocks  # type: ignore
            return value
        if blocks.size == 1:
            value: scalar = blocks.item()
            return value

        # if the number of slices is less than ndim, we still need to rotate the remaining axes
        for d in range(d + 1, self.ndim):
            blocks = np.moveaxis(blocks, 0, -1)
        return BlockArray(blocks)

    @staticmethod
    def _verify_pre_split_data(blocks: np.ndarray) -> tuple[Sequence[Sequence[int]], tuple[int, ...], np.dtype]:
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
                    f"Blocks must all have the same dtype {dtype},"
                    f"found block at {block_index} with dtype {block.dtype}"
                )
            if block.ndim != ndim:
                raise ValueError(
                    f"Blocks must all have the same number of dimensions {ndim},"
                    f"found block at {block_index} with {block.ndim} dimensions"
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
    def new(blocks: NDArray[np.generic]) -> Array:
        """Create a new BlockArray from an array of blocks.

        The data is not copied.
        If there is only one block, the block is returned directly.

        Args:
            blocks: The blocks to use for the new BlockArray.
        """
        if blocks.size == 1:
            return blocks.item()
        elif blocks.size == 0:
            raise ValueError("Cannot create a BlockArray with no blocks")
        return BlockArray(blocks)


T = TypeVarTuple("T")


def blocked(block_array: BlockArray, *args: *T) -> Generator[tuple[BlockArray, *T], None, None]:
    """An iterator for block-wise iteration over a set of BlockArrays.

    The first argument _must_ be a blockarray. The blocks are defined such that they are all within one subblock for all arrays,
    i.e. the slices do not cross a subblock boundary for any of the input arrays
    """
    for a in args:
        if isinstance(a, BlockArray) and a is not block_array and a.boundaries != block_array.boundaries:
            raise ValueError("All BlockArrays must have the same boundaries to be iterated over together")
            # todo: this check is not fail-safe. We could have the same block array
            # as input and output, but with a different transposition.
            # This gives incorrect behavior because the blocks are overwritten before being used for the later blocks.
            # We should check that the block structure is the same, not just the boundaries.

    boundaries_ex = tuple(((0,) + tuple(b) + (size,)) for b, size in zip(block_array.boundaries, block_array.shape))
    for idx, block in np.ndenumerate(block_array.blocks):
        slices = tuple(
            slice(boundaries_ex[d][i], boundaries_ex[d][i + 1]) if sh != 1 else slice(None)
            for d, (i, sh) in enumerate(zip(idx, block_array.shape))
        )
        parts = (block,)
        for a in args:
            if isinstance(a, Array):
                broadcast_slices = tuple(s if sa != 1 else slice(None) for s, sa in zip(slices, a.shape))
                parts += (a[broadcast_slices],)
            else:
                parts += (a,)

        yield parts  # type: ignore


# def blocked(args: tuple[Array | scalar, ...]) -> Generator[Any, None, None]:
#     """An iterator for block-wise iteration over a set of BlockArrays.

#     The blocks are defined such that they are all within one subblock for all arrays,
#     i.e. the slices do not cross a subblock boundary for any of the input arrays
#     """
#     block_arrays: list[BlockArray] = [a for a in args if isinstance(a, BlockArray)]
#     ndim = len(block_arrays[0].boundaries)

#     # determine the split points along all axes
#     positions = []
#     for d in range(ndim):
#         p = {0}  # 0 is always a split point
#         for a in block_arrays:
#             p.update(a.boundaries[d])  # all internal boundaries are split points
#             if a.shape[d] != 1:  # the end of the array is a split point if the axis is not of length 1 (broadcast)
#                 p.add(a.shape[d])
#         if len(p) == 1:  # no split points or end points found, this means all axes are broadcast (all length 1)
#             p.add(np.max([a.shape[d] for a in args if isinstance(a, Array)]))
#         positions.append(tuple(sorted(p)))

#     # iterate over all subblocks, return respective slices for each input
#     sub_block_count = tuple(len(p) - 1 for p in positions)
#     for sub_block_index in np.ndindex(sub_block_count):
#         slices = [slice(positions[d][i], positions[d][i + 1]) for d, i in enumerate(sub_block_index)]
#         arrays = []
#         for a in args:
#             if isinstance(a, Array):
#                 # to allow broadcasting, don't split along singleton dimensions
#                 arrays.append(a[tuple(s if sa != 1 else slice(None) for s, sa in zip(slices, a.shape))])
#             else:
#                 arrays.append(a)  # scalar, just return the value
#         yield tuple(arrays)


def _as_ndarray(x):
    """Convert a BlockArray to a numpy ndarray of objects.

    Also accepts Arrays, which are treated as BlockArrays with one block.
    """
    if isinstance(x, BlockArray):
        return x.blocks
    elif isinstance(x, Array):
        return np.array(x, dtype=object).reshape((1,) * x.ndim)
    else:
        return x


def block_iter(*args) -> Generator[tuple[Array, ...], None, None]:
    """Iterates over all blocks of the input BlockArrays, returning the corresponding blocks for each input array.
    Instead of BlockArrays, also accepts Arrays, which are treated as BlockArrays with one block,
    and numpy object arrays holding Arrays.
    """
    # arguments are BlockArray, Array or NDArray[Array]
    args = [_as_ndarray(x) for x in args]
    for idx in np.ndindex(args[0].shape):
        if len(args) == 1:
            yield args[0][idx]  # type: ignore # todo adapt signature or remove this special case
        else:
            yield tuple(a[idx] for a in args)  # type: ignore


def block_enumerate(*args) -> Generator[tuple[Any, ...], None, None]:
    # arguments are BlockArray, Array or NDArray[Array]
    args = [_as_ndarray(x) for x in args]
    for idx in np.ndindex(args[0].shape):
        yield idx, *tuple(a[idx] for a in args)


def block_map(x: Array | NDArray[np.generic], func: Callable) -> np.ndarray:
    """Map a function over all blocks of a BlockArray
    Args:
        x: The BlockArray. An Array is treated as a BlockArray with 1 block
        func: The function to apply to each block
    Returns:
        np.ndarray of objects with the results.
    """
    x = _as_ndarray(x)
    blocks = np.empty_like(x, dtype=object)
    for idx, block in np.ndenumerate(x):
        blocks[idx] = func(block)

    return blocks


def block_shape(x: Array) -> tuple[int, ...]:
    """Returns the number of blocks in each dimension of the BlockArray

    Args:
        x: The BlockArray. An Array is treated as a BlockArray with one block
    Returns:
        tuple with the number of blocks in each dimension
    """
    return _as_ndarray(x).shape


def split_equally(shape: tuple[int, ...], n_domains: Sequence[int]) -> Sequence[Sequence[int]]:
    """Split the array into approximately equally sized domains.

    Args:
        shape: The shape of the array to split.
        n_domains: The number of domains to split the array into along each dimension.
            The domains will have approximately equal size.
    Returns:
        A sequence of internal boundaries along which to split the array, specified as a sequence of integers for
            each dimension.
    """
    boundaries = []
    for n, length in zip(n_domains, shape):
        if not (1 <= n <= length):
            raise ValueError(f"Number of domains {n} must be between 1 and the length of the array {length}")

        smaller_size = length // n
        larger_count = length % n
        smaller_count = n - larger_count
        positions = np.cumsum((smaller_size + 1,) * larger_count + (smaller_size,) * smaller_count)
        boundaries.append(positions[:-1])

    return boundaries


if __name__ == "__main__":
    from wavesim.engine.numpyarray import NumpyArray

    a = NumpyArray(np.arange(24).reshape(4, 6))
    block_array = BlockArray(a, boundaries=[[2], [3]])
    print(block_array.gather())

    sliced = block_array[2, 2:5]
    print(sliced.gather())

    sliced = block_array[1:3, 2:5]
    print(sliced.gather())
