from typing import Iterable, SupportsIndex, Sequence

import numpy as np
from numpy.typing import NDArray

shape_like = Sequence[int] | NDArray[np.integer]
float_shape_like = Sequence[float | int] | NDArray[np.integer | np.floating]
array_index = SupportsIndex | tuple[SupportsIndex, ...]
array_slices = slice | SupportsIndex | tuple[slice | SupportsIndex, ...]


def slices_to_pos(slices: array_slices, shape: shape_like) -> list[tuple[int, int, int]]:
    """Convert a tuple of slices to start and end position

    This function processes integer indices, slices with positive, negative and None entries
    and returns start and end positions for each dimensions,
    and a boolean array indicating which dimensions were indexed with integers (which should be squeezed in the output field).

    Args:
        slices: a single integer or slice, a tuple of integer/slice objects.
        shape: shape of the array, used to convert negative indices to positions counted from the end of the array
    Returns:
        tuple of start position (inclusive) and end position (exclusive)
    Raises:
        ValueError: if the number of slices does not match the number of dimensions of the array
        IndexError: if the slice is out of bounds for the array
    """
    if not isinstance(slices, tuple):
        slices = (slices,)
    return [_slice_slice(s, l) if isinstance(s, slice) else _int_slice(s, l) for s, l in zip(slices, shape)]


def _slice_slice(s, l):
    s_start, s_stop, s_step = s.indices(l)
    s_stop = max(s_stop, s_start)  # if start > stop, use zero-length slice
    if s_step != 1:
        raise ValueError("Only slices with step=1 are supported")
    return s_start, s_stop, True


def _int_slice(s, l):
    s = int(s)
    s = s + l if s < 0 else s
    if not 0 <= s < l:
        raise IndexError(f"Index {s} is out of bounds for array of length {l}")
    return s, s + 1, 0
