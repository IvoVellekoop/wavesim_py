from abc import ABC
from typing import Sequence, Optional, Iterable, Union
import numpy as np
from multipledispatch import dispatch

from .array import scalar, shape_type, Array, _mix, _divide, _multiply, _matmul, _scale, _inner_product
from .numpyarray import NumpyArray
from numpy.typing import NDArray
from itertools import chain, cycle


class _MultiArray(Array, ABC):
    def __init__(self, blocks: NDArray[Array], *, shape: shape_type, pos: Optional[shape_type] = None):
        """Construct a MultiArray from a sequence of sub-arrays.

        This constructor performs a few checks. It checks if all sub-arrays are of the same dtype
        and have the same number of dimensions. It also checks

        Args:
            blocks: An array of sub-arrays that together form the MultiArray.
            shape: The shape of the MultiArray.
            pos: The position of the MultiArray. If not provided, the position is set to (0, 0, ...).
        """
        if pos is None:
            pos = (0,) * len(shape)

        dtype = blocks.flat[0].dtype
        super().__init__(pos, shape, dtype)
        self.blocks = self._check_blocks(blocks)

    def _check_blocks(self, new_blocks: Iterable[Array]):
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
        return iter(self.blocks.flat)


class BlockArray(_MultiArray):
    """An array consisting of multiple sub-arrays.

    The sub-arrays must be non-overlapping and cover the entire array.
    Different MultiArrays can be combines through addition, multiplication, etc, only if their sub-arrays have the same size.
    Used for domain decomposition.
    """

    def __init__(self, x: Optional[Array], /, *, boundaries: Sequence[Sequence[int]] = None):
        """
        Args:
            x: data Array that is split into blocks. dtype and array class are taken from this array.
                todo: when data is None, the blocks should be set to NullArrays
            boundaries: list of tuples with the boundaries of the blocks along each dimension.
                each of the blocks must either lie completely inside x or completely outside.
                Blocks that lie outside the input data array are allocated as new arrays matching the dtype and class of the input data array.
                The data of these edge arrays is not initialized.
            The boundaries must include start and end point, which are equivalent to ``pos`` and ``pos+shape``
        """

        # determine dimensions of the blocks array
        blocks_shape = [len(b) - 1 for b in boundaries]
        ndim = len(blocks_shape)
        if ndim != x.ndim:
            raise ValueError("Number of boundaries must match the number of dimensions of the data array")
        blocks = np.empty(blocks_shape, dtype=object)

        # fill block by block
        for block_index in np.ndindex(blocks.shape):
            slices = [slice(b[i], b[i + 1]) for i, b in zip(block_index, boundaries)]
            shape = tuple([b[i + 1] - b[i] for i, b in zip(block_index, boundaries)])
            d = x[*slices]
            if d is None:
                pos = [b[i] for i, b in zip(block_index, boundaries)]
                blocks[block_index] = x.factory().new(pos=pos, shape=shape)
            elif d.shape != d.shape:
                raise ValueError(
                    "A block should either lie inside `x` completely, or outside of it completely, it cannot overlap with the edge of `x`"
                )
            else:
                blocks[block_index] = d

        # find start and end
        pos = [b[0] for b in boundaries]
        shape = [b[-1] - b[0] for b in boundaries]
        self.blocks = blocks
        self.boundaries = boundaries
        super().__init__(blocks, shape=shape, pos=pos)

    def _slice(self, slices: tuple[slice, ...]) -> "Array":
        # slice each of the subarrays.
        parts = [sub[slices] for sub in self.blocks.flat]
        parts = np.array(parts, dtype=object).reshape(self.blocks.shape)  # reshape to the original shape

        # remove any empty slices that may be at the edges of the array
        non_empty = np.array([p is not None and p.size > 0 for p in parts.flat], dtype=bool).reshape(self.blocks.shape)
        # Find the indices of non-zero elements
        non_zero_indices = np.nonzero(non_empty)

        # Calculate the minimum and maximum indices along each dimension
        bounding_box_slices = [slice(np.min(indices), np.max(indices) + 1) for indices in non_zero_indices]
        parts = parts[*bounding_box_slices]
        if parts.size == 1:
            return parts.flat[0]

        return BlockArray(parts)  # 0, 2 or more parts


class SparseArray(_MultiArray):
    """An array consisting of multiple sub-arrays, where only a few sub-arrays are non-zero."""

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

    def _slice(self, slices: tuple[slice, ...]) -> "Array":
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


@dispatch(scalar, Array, scalar, Array, SparseArray)
def _mix(alpha: scalar, a: Array, beta: scalar, b: Array, out: SparseArray):
    """Computes out->α·a + β·b."""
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
