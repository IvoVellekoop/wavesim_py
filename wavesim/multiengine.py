from typing import Sequence, Optional
import numpy as np

from .engine import scalar, shape_type, Array, Engine
from .numpyengine import NumpyArray
from .functions import add, inner_product, scale, multiply, matmul, mix


class MultiArray(Array):
    """An array consisting of multiple sub-arrays.

    Used for domain decomposition and sparse arrays.
    """

    def gather(self):
        total = NumpyArray(np.zeros(self.shape, dtype=np.complex64), self.pos)
        add(total, self, out=total)  # mix in
        return total.gather()

    def __init__(self, subarrays: Sequence[Array], shape: shape_type, pos: Optional[shape_type] = None):
        if pos is None:
            pos = (0,) * len(shape)

        # check if all subarrays fit in the array bounds
        for sub in subarrays:
            if any([sp < p or sp + ss > p + s for sp, ss, p, s in zip(sub.pos, sub.shape, pos, shape)]):
                raise IndexError(
                    f"Subarray is out of bounds. Subarray position {sub.pos} and shape {sub.shape} must be within the array bounds with position {pos} and shape {shape}"
                )

        self.subarrays = subarrays
        super().__init__(pos, shape, _multiengine)

    @property
    def is_multi(self) -> bool:
        return True

    def __iter__(self):
        return iter(self.subarrays)

    def _slice(self, slices: Sequence[slice]) -> "Array":
        # add the position to the slices
        slices = [slice(p + s.start, p + s.stop) for p, s in zip(self.pos[: len(slices)], slices)]

        # slice each of the subarrays. This automatically adjust bounds and returns None if the slice is out of bounds
        parts = [sub[slices] for sub in self.subarrays]

        # remove None parts
        parts = [p for p in parts if p is not None]

        if len(parts) == 1:
            return parts[0]

        return MultiArray(parts)  # 0, 2 or more parts


class _MultiEngine(Engine):
    """Engine for MultiArray objects

    For all operations, all inputs and outputs must be MultiArray objects, with
    the same number of sub-arrays.
    Each corresponding sub-array in inputs and outputs must have the same position, shape, and engine.
    These parameters may vary between sub-arrays.

    Note:
        The only operation that combines MultiArrays with other arrays is the mix operation.
    """

    def matmul(self, matrix: MultiArray, x: MultiArray, axis: int, *, out: MultiArray):
        for submatrix, subx, subout in zip(matrix, x, out):
            matmul(submatrix, subx, axis, out=subout)

    def mix(self, alpha: scalar, a: MultiArray, beta: scalar, b: MultiArray, *, out: MultiArray):
        for suba, subb, subout in zip(a, b, out):
            mix(alpha, suba, beta, subb, out=subout)

    def inner_product(self, a: MultiArray, b: MultiArray) -> complex:
        return sum(inner_product(suba, subb) for suba, subb in zip(a, b))

    def scale(self, alpha: scalar, a: MultiArray, *, offset: scalar = 0.0, out: MultiArray):
        for suba, subout in zip(a, out):
            scale(alpha, suba, offset=offset, out=subout)

    def multiply(self, a: MultiArray, b: MultiArray, out: MultiArray):
        for suba, subb, subout in zip(a, b, out):
            multiply(suba, subb, out=subout)


_multiengine = _MultiEngine()  # singleton instance of the MultiEngine
