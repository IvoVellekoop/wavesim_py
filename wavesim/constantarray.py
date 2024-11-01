from typing import Iterable

import numpy as np

from wavesim.array import Array, scalar, array_like
from wavesim.dispatcher import dispatch
from wavesim.index_utils import shape_like, Shape


class ConstantArray(Array):
    """Array that contains a constant value, not writable"""

    def __init__(self, value: array_like, shape: shape_like, dtype=None):
        self.value = np.asarray(value, dtype=dtype)
        if self.value.shape != ():
            raise ValueError("Constant value must be a scalar")
        if dtype is None:
            dtype = self.value.dtype
        super().__init__(shape=shape, dtype=dtype)

    def gather(self) -> np.ndarray:
        return np.full(self.shape, self.value, dtype=self.dtype)

    @property
    def is_full(self):
        return False

    def transpose(
        self, axes: int | Iterable[int], to: int | Iterable[int] | None = None, ndim: int | None = None
    ) -> Array:
        from_axes, new_axes, all_axes = self._parse_transpose(axes, to, ndim)
        return ConstantArray(
            self.value, shape=[self.shape[a] if a != Shape.broadcast else Shape.broadcast for a in all_axes]
        )

    def _slice(self, slices: tuple[slice, ...]) -> Array:
        return ConstantArray(self.value, shape=[s.stop - s.start for s in slices])


@dispatch
def mix(
    alpha: scalar, a: ConstantArray | Array | scalar, beta: scalar, b: ConstantArray | Array | scalar, /, *, out: Array
):
    """Computes out = α·a + β·b"""
    mix(alpha, _get_value(a), beta, _get_value(b), out=out)


@dispatch
def lerp(
    a: ConstantArray | Array | scalar,
    b: ConstantArray | Array | scalar,
    weight: ConstantArray | Array | scalar,
    /,
    *,
    out: Array,
):
    """Computes out = a*weight + b * (1-weight)"""
    lerp(_get_value(a), _get_value(b), _get_value(weight), out=out)


@dispatch
def multiply(a: ConstantArray | Array | scalar, b: ConstantArray | Array | scalar, /, *, out: Array):
    """Computes out = a*b"""
    multiply(_get_value(a), _get_value(b), out=out)


@dispatch
def divide(a: ConstantArray | Array | scalar, b: ConstantArray | Array | scalar, /, *, out: Array):
    """Computes out = a/b"""
    divide(_get_value(a), _get_value(b), out=out)


@dispatch
def scale(alpha: scalar, a: ConstantArray | Array | scalar, offset: scalar, /, *, out: Array):
    """Computes out = α·a + offset"""
    scale(alpha, _get_value(a), offset, out=out)


@dispatch
def inner_product(a: ConstantArray | Array | scalar, b: ConstantArray | Array | scalar, /) -> complex:
    return inner_product(_get_value(a), _get_value(b))


@dispatch
def copy(value: ConstantArray, /, *, out: Array):
    """Copies constant data into the out array."""
    copy(value.value.item(), out=out)


@dispatch
def copy(value: scalar, /, *, out: ConstantArray):
    """Copies constant data into the out array."""
    out.value[...] = value


def _get_value(x: Array) -> scalar | Array:
    """Converts a ConstantArray to a scalar"""
    if isinstance(x, ConstantArray):
        return x.value.item()
    return x
