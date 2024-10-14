from typing import Sequence
import numpy as np

from .base import scalar, Array, Engine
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

    def __init__(self, subarrays: Sequence[Array], pos=None, shape=None):
        self.subarrays = subarrays
        if len(subarrays) == 0:
            zeros = (0,) * len(pos)
            super().__init__(zeros, zeros, _multiengine)
            return

        ndim = subarrays[0].ndim
        if pos is None:
            pos = tuple([min(sub.pos[d] for sub in subarrays) for d in range(ndim)])
        if shape is None:
            shape = tuple([max(sub.pos[d] + sub.shape[d] for sub in subarrays) - pos[d] for d in range(ndim)])

        super().__init__(pos, shape, _multiengine)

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
