from typing import Iterable, SupportsIndex, Sequence

import numpy as np
from numpy.typing import NDArray

shape_like = Sequence[int] | NDArray[np.integer]
array_index = SupportsIndex | tuple[SupportsIndex, ...]
array_slices = slice | SupportsIndex | tuple[slice | SupportsIndex, ...]


def slices_to_pos(
    slices: array_slices, shape: shape_like
) -> tuple[NDArray[np.integer], NDArray[np.integer], NDArray[np.bool_]]:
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
    if not isinstance(slices, Iterable):
        slices = (slices,)
    ndim = len(slices)
    if ndim > len(shape):  # type: ignore
        raise ValueError(f"The number of slices should be less than or equal to the dimensionality of the array {ndim}")

    is_integer = np.fromiter((not isinstance(s, slice) for s in slices), dtype=bool)
    slice_start = np.fromiter((s if is_int else (s.start or 0) for is_int, s in zip(is_integer, slices)), dtype=int)  # type: ignore
    slice_stop = np.fromiter(((s if is_int else (s.stop if s.stop is not None else ss)) for is_int, s, ss in zip(is_integer, slices, shape)), dtype=int)  # type: ignore

    # treat out of bound slices:
    # truncate slices that are out of bounds to the array shape
    # convert negative indices to positions counted from the end of the array
    # make zero slice if start > stop
    npshape = np.array(shape, dtype=int)
    slice_start = np.where(slice_start < 0, slice_start + npshape, slice_start)
    slice_stop = np.minimum(slice_stop, npshape)
    slice_stop = np.where(slice_stop < 0, slice_stop + npshape, slice_stop)
    slice_stop += is_integer  # for integer indices, the stop position is start + 1
    slice_start = np.minimum(slice_start, slice_stop)  # zero-sized arrays if start > stop
    if slice_start.min() < 0 or slice_stop.min() < 0:
        if any(slice_start[is_integer] < 0) or any(slice_stop[is_integer] < 0):
            # integer index out ouf bounds: raise error
            raise IndexError(f"Index out of bounds for shape {shape}")
        else:
            # slice out of bounds: make slice empty
            slice_start = np.maximum(slice_start, 0)
            slice_stop = np.maximum(slice_stop, 0)
    if (np.maximum(slice_start, slice_stop) - npshape).max() > 0:
        if any(slice_start[is_integer] >= npshape[is_integer]) or any(slice_stop[is_integer] > npshape[is_integer]):
            raise IndexError(f"Index out of bounds for shape {shape}")
        else:
            slice_start = np.minimum(slice_start, npshape - 1)
            slice_stop = np.minimum(slice_stop, npshape - 1)

    # Special case for broadcasting that allows us to select a region in a broadcast array.
    # If the input array has length 1 along this dimension, also return an 1-element slice
    #  (which can be broadcast to any size), unless the slice size is 0, which means we should return an empty slice.
    broadcast = np.logical_and(slice_stop - slice_start > 0, npshape == 1)
    slice_start[broadcast] = 0
    slice_stop[broadcast] = 1
    return slice_start, slice_stop, is_integer
