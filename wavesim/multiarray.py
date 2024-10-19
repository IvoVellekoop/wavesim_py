from abc import ABC
from itertools import chain
from typing import Sequence, Optional, Iterable, Union
import numpy as np
from multipledispatch import dispatch
from numpy.typing import NDArray

from .array import scalar, shape_type, Array, _mix, _divide, _multiply, _matmul, _scale, _inner_product
from .numpyarray import NumpyArray


class _MultiArray(Array, ABC):
    def __init__(self, blocks: NDArray[Array], /, *, shape: shape_type, pos: Optional[shape_type] = None):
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

        The blocks in the multiarray may change when the multiarray is used as an output.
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
            if any([sp < p or sp + ss > p + s for sp, ss, p, s in zip(block.pos, block.shape, self.pos, self.shape)]):
                raise IndexError(
                    f"Subarray is out of bounds. Subarray position {block.pos} and shape {block.shape}"
                    f" must be within the array bounds with position {self.pos} and shape {self.shape}"
                )
        return new_blocks

    def gather(self):
        """Combine the sub-arrays into a single array

        This is done by adding this array to a numpy zero array.
        """
        total = NumpyArray(np.zeros(self.shape, self.dtype), pos=self.pos)
        _mix(1.0, self, 1.0, total, total)
        return total.gather()

    def __iter__(self):
        return self.blocks.flat


class BlockArray(_MultiArray):
    """An array consisting of multiple sub-arrays.

    The sub-arrays must be non-overlapping and cover the entire array.
    Different MultiArrays can be combines through addition, multiplication, etc, only if their sub-arrays have the same size.
    Used for domain decomposition.
    """

    def __init__(self, x: Union[Array, NDArray[Array]], /, *, boundaries: Sequence[Sequence[int]]):
        """
        Args:
            x: data Array that is split into blocks. dtype and array class are taken from this array.
                alternatively, an array of Arrays can be provided to use already split data.
            boundaries: list of tuples with the boundaries of the blocks along each dimension.
                The boundaries must include start and end point, which are equivalent to ``pos`` and ``pos+shape``
        """
        if len(boundaries) != x.ndim:
            raise ValueError("Number of boundary lists must match the number of dimensions of the data array")

        if isinstance(x, Array):
            # determine dimensions of the blocks array
            blocks_shape = [len(b) - 1 for b in boundaries]
            blocks = np.empty(blocks_shape, dtype=object)

            # fill block by block
            for block_index in np.ndindex(blocks.shape):
                slices = tuple([slice(b[i], b[i + 1]) for i, b in zip(block_index, boundaries)])
                shape = tuple([b[i + 1] - b[i] for i, b in zip(block_index, boundaries)])
                d = x[slices]
                if d is None or d.shape != shape:
                    raise ValueError("A block should lie inside `x` completely")
                blocks[block_index] = d

            # find total pos and shape
            pos = [b[0] for b in boundaries]
            shape = [b[-1] - b[0] for b in boundaries]
        else:
            # block is already split. Remove edges that are None completely
            has_block = np.flatnonzero(x != None)
            first = np.unravel_index(has_block[0], x.shape)
            last = np.unravel_index(has_block[-1], x.shape)
            block_selection = tuple([slice(f, l + 1) for f, l in zip(first, last)])
            blocks = x[block_selection]

            # adjust start and end points of the boundaries
            pos = x[first].pos
            shape = [p + s - p0 for p, s, p0 in zip(x[last].pos, x[last].shape, pos)]
            boundaries = [(p, *b[f + 1 : l + 1], p + s) for b, f, l, p, s in zip(boundaries, first, last, pos, shape)]

        self.blocks = blocks
        self.boundaries = boundaries
        super().__init__(blocks, shape=shape, pos=pos)

    def _slice(self, slices: tuple[slice, ...]) -> Optional[Array]:
        # slice each of the blocks
        sliced_blocks = np.array([block[slices] for block in self.blocks.flat], dtype=object)
        sliced_blocks = sliced_blocks.reshape(self.blocks.shape)
        return BlockArray.simplified(sliced_blocks, boundaries=self.boundaries)  # 0, 2 or more parts

    @staticmethod
    def simplified(blocks: NDArray[Array], /, *, boundaries: Sequence[Sequence[int]]) -> Optional[Array]:
        """Construct a BlockArray from a sequence of sub-arrays."""
        b = BlockArray(blocks, boundaries=boundaries)
        block_count = b.blocks.size
        if block_count == 0:
            return None
        if block_count == 1:
            return b.blocks.flat[0]


class SparseArray(_MultiArray):
    """An array consisting of multiple sub-arrays that together only cover a fraction of the volume."""

    def __init__(self, blocks: Sequence[Array], shape: shape_type, *, pos: Optional[shape_type] = None):
        # check if all subarrays fit in the array bounds
        super().__init__(np.array(blocks, dtype=object), shape=shape, pos=pos)
        for sub in blocks:
            if any([sp < p or sp + ss > p + s for sp, ss, p, s in zip(sub.pos, sub.shape, self.pos, shape)]):
                raise IndexError(
                    f"Subarray is out of bounds. Subarray position {sub.pos} and shape {sub.shape} must be within the array bounds with position {pos} and shape {shape}"
                )

    def __setitem__(self, slices: Sequence[Union[slice, int]], value: Union[Array, scalar]):
        raise NotImplementedError("SparseArray does not support setting values through a slice")

    def _slice(self, slices: tuple[slice, ...]) -> Optional[Array]:
        # slice each of the subarrays. This automatically adjust bounds and returns None if the slice is out of bounds
        parts = [sub[slices] for sub in self.blocks]

        # remove None parts
        parts = [p for p in parts if p is not None]

        if len(parts) == 1:
            return parts[0]

        # compute the shape of the output from the slices
        sh = [(s.stop - s.start) // s.step for s in slices]

        return SparseArray(parts, shape=sh)  # 0, 2 or more parts


@dispatch(_MultiArray, Array, Array)
def _divide(a: _MultiArray, b: Array, out: Array):
    np.divide(a.d, b.d, out=out.d)


@dispatch(scalar, _MultiArray, scalar, Array, SparseArray)
def _mix(alpha: scalar, a: Array, beta: scalar, b: Array, out: SparseArray):
    """Computes out->α·a + β·b."""
    raise ValueError("SparseArray cannot be used as output in this operation")


@dispatch(scalar, SparseArray, scalar, SparseArray, SparseArray)
def _mix(alpha: scalar, a: SparseArray, beta: scalar, b: SparseArray, out: SparseArray):
    """Computes out->α·a + β·b."""
    if alpha != 1.0 or beta != 1.0:
        raise ValueError("SparseArray cannot be used as output in this operation")
    a.blocks = a._check_blocks(tuple(chain(a, b)))


@dispatch(scalar, _MultiArray, scalar, Array, SparseArray)
def _mix(alpha: scalar, a: Array, beta: scalar, b: Array, out: SparseArray):
    raise ValueError("SparseArray cannot be used as output in this operation")


@dispatch(scalar, Array, scalar, Array, SparseArray)
def _mix(alpha: scalar, a: Array, beta: scalar, b: Array, out: SparseArray):
    raise ValueError("SparseArray cannot be used as output in this operation")


@dispatch(scalar, _MultiArray, scalar, Array, Array)
def _mix(alpha: scalar, a: _MultiArray, beta: scalar, b: Array, out: Array):
    """Computes out->α·a + β·b."""
    for block in a.blocks.flat:
        _mix(alpha, block, beta, b[block.slices], out[block.slices])


@dispatch(Array, _MultiArray, int, NumpyArray)
def _matmul(matrix: Array, x: _MultiArray, axis: int, out: NumpyArray):
    raise NotImplementedError(f"{matrix} @ {x} -> {out}")


@dispatch(_MultiArray, Array, Array)
def _multiply(a: _MultiArray, b: Array, out: Array):
    for block in a.blocks.flat:
        _multiply(block, b[block.slices], out[block.slices])


@dispatch(scalar, _MultiArray, scalar, Array)
def _scale(alpha: scalar, a: _MultiArray, offset: scalar, out: Array):
    for block in a.blocks.flat:
        _scale(alpha, block, offset, out[block.slices])


@dispatch(_MultiArray, Array)
def _inner_product(a: _MultiArray, b: Array) -> complex:
    inner = 0.0
    for block in a.blocks.flat:
        inner += _scale(block, b[block.slices])

    # todo: optimize for a==b
    return inner.real if a is b else inner  # remove small imaginary part if present
