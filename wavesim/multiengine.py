from typing import Sequence, Optional
import numpy as np

from .engine import scalar, shape_type, Array
from .numpyengine import NumpyArray


class MultiArray(Array):
    """An array consisting of multiple sub-arrays.

    Used for domain decomposition and sparse arrays.
    """

    def gather(self):
        total = NumpyArray(np.zeros(self.shape, dtype=np.complex64), pos=self.pos)
        total.add(total, self)  # mix in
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
        super().__init__(pos, shape)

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

    def matmul(self, matrix: "MultiArray", x: "MultiArray", axis: int):
        for submatrix, subx, subout in zip(matrix, x, self):
            subout.matmul(submatrix, subx, axis)

    def mix(self, alpha: scalar, a: "MultiArray", beta: scalar, b: "MultiArray"):
        if not a.is_multi:
            a = (a,)
        if not b.is_multi:
            b = (b,)
        for suba, subb, subout in zip(a, b, self):
            subout.mix(alpha, suba, beta, subb)

    def inner_product(self, a: "MultiArray") -> complex:
        return sum(suba.inner_product(subb) for suba, subb in zip(a, self))

    def scale(self, alpha: scalar, a: "MultiArray", *, offset: scalar = 0.0):
        for suba, subout in zip(a, self):
            suba(alpha, suba, offset=offset)

    def multiply(self, a: "MultiArray", b: "MultiArray"):
        for suba, subb, subout in zip(a, b, self):
            subout.multiply(suba, subb)

    def divide(self, a: "MultiArray", b: "MultiArray"):
        for suba, subb, subout in zip(a, b, self):
            subout.divide(suba, subb)
