from abc import ABC
from typing import Sequence, Optional
import numpy as np

from .array import scalar, shape_type, Array
from .numpyarray import NumpyArray
from numpy.typing import NDArray
from itertools import chain


class _MultiArray(Array, ABC):
    def __init__(self, blocks: NDArray[Array], *, shape: shape_type = None, pos: Optional[shape_type] = None):
        self.blocks = np.array(blocks, dtype=object)
        first_block = self.blocks.flat[0]
        if any(not isinstance(block, Array) for block in self.blocks.flat):
            raise ValueError("All sub-arrays must be of type Array")

        dtype = first_block.dtype
        if any(sub.dtype != dtype for sub in self.blocks.flat):
            raise ValueError("All sub-arrays must have the same dtype")
        if pos is None:
            pos = (0,) * first_block.ndim
        super().__init__(pos, shape, dtype)

    def gather(self):
        total = NumpyArray(np.zeros(self.shape, self.dtype), pos=self.pos)
        total.mix(1.0, total, 1.0, self)
        return total.gather()

    def matmul(self, matrix: Array, x: Array, axis: int):
        for submatrix, subx, subout in zip(matrix, x, self):
            subout.matmul(submatrix, subx, axis)

    def inner_product(self, a: Array) -> complex:
        return sum(suba.inner_product(subb) for suba, subb in zip(a, self))

    def scale(self, alpha: scalar, a: "BlockArray", *, offset: scalar = 0.0):
        for suba, subout in zip(a, self):
            suba(alpha, suba, offset=offset)

    def _mix_into(self, alpha: scalar, beta: scalar, b: Array, *, out: Array) -> bool:
        for block in self.blocks.flat:
            out[block.slices].mix(alpha, block, beta, b[block.slices])
        return True

    def __iter__(self):
        return iter(self.blocks)


class BlockArray(_MultiArray):
    """An array consisting of multiple sub-arrays.

    The sub-arrays must be non-overlapping and cover the entire array.
    Different MultiArrays can be combines through addition, multiplication, etc, only if their sub-arrays have the same size.
    Used for domain decomposition.
    """

    def __init__(self, blocks: NDArray[Array]):
        """
        Args:
            blocks: An array of sub-arrays that together form the BlockArray.
                The blocks must be non-overlapping and cover the entire array.
                Along each axis, the blocks must be sorted by position and have the same size
                The blocks must have the same dtype, but may have different Array classes
        """

        # Test if the blocks are non-overlapping and have the same size along each dimension
        first_block = blocks.flat[0]
        ndim = first_block.ndim
        pos = first_block.pos
        shape = np.zeros(ndim, dtype=int)

        for d in range(ndim):
            start = pos[d]
            for i in range(blocks.shape[d]):
                slice_of_blocks = np.take(blocks, i, axis=d)
                width = slice_of_blocks.flat[0].shape[d]
                for block in slice_of_blocks.flat:
                    if block.pos[d] != start:
                        raise ValueError("All sub-arrays must have the same position")
                    if block.shape[d] != width:
                        raise ValueError("All sub-arrays must have the same shape")
                start += width
            shape[d] = start - pos[d]

        super().__init__(blocks, shape=shape, pos=pos)

    def _slice(self, slices: tuple[slice, ...]) -> "Array":
        # slice each of the subarrays.
        parts = [sub[slices] for sub in self.blocks.flat]
        parts = np.array(parts, dtype=object).reshape(self.blocks.shape)  # reshape to the original shape

        # remove any empty slices that may be at the edges of the array
        non_empty = np.array([p.size > 0 for p in parts.flat], dtype=bool).reshape(self.blocks.shape)
        # Find the indices of non-zero elements
        non_zero_indices = np.nonzero(non_empty)

        # Calculate the minimum and maximum indices along each dimension
        bounding_box_slices = [slice(np.min(indices), np.max(indices) + 1) for indices in non_zero_indices]
        parts = parts[*bounding_box_slices]
        if parts.size == 1:
            return parts.flat[0]

        return BlockArray(parts)  # 0, 2 or more parts

    def _mix(self, alpha: scalar, a: "BlockArray", beta: scalar, b: "BlockArray"):
        for suba, subb, subout in zip(a, b, self):
            subout.mix(alpha, suba, beta, subb)

    def multiply(self, a: "BlockArray", b: "BlockArray"):
        for suba, subb, subout in zip(a, b, self):
            subout.multiply(suba, subb)

    def divide(self, a: "BlockArray", b: "BlockArray"):
        for suba, subb, subout in zip(a, b, self):
            subout.divide(suba, subb)


class SparseArray(_MultiArray):
    """An array consisting of multiple sub-arrays, where only a few sub-arrays are non-zero."""

    def __init__(self, blocks: Sequence[Array], shape: shape_type, *, pos: Optional[shape_type] = None):
        # check if all subarrays fit in the array bounds
        super().__init__(blocks, shape=shape, pos=pos)
        for sub in blocks:
            if any([sp < p or sp + ss > p + s for sp, ss, p, s in zip(sub.pos, sub.shape, self.pos, shape)]):
                raise IndexError(
                    f"Subarray is out of bounds. Subarray position {sub.pos} and shape {sub.shape} must be within the array bounds with position {pos} and shape {shape}"
                )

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

    def _mix(self, alpha: scalar, a: "SparseArray", beta: scalar, b: "SparseArray"):
        if alpha != 1.0 or beta != 1.0:
            raise NotImplementedError("Mixing with alpha and beta is not implemented for SparseArray")
        self.blocks = np.array(tuple(chain(a, b)), dtype=object)

    def scale(self, alpha: scalar, a: "Array", *, offset: scalar = 0.0):
        if offset != 0.0:
            raise NotImplementedError("Offset is not implemented for SparseArray")
        super().scale(alpha, a)
