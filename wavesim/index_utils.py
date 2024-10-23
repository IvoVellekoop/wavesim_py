from typing import Iterable, Union, Optional, SupportsIndex, Sequence

import numpy as np
from numpy._typing import NDArray

shape_like = Sequence[SupportsIndex]
slice_entry = Union[slice, SupportsIndex]


class Shape(np.ma.MaskedArray):
    """A type for array shapes

    This type is used to represent the shape of an array. It is a subclass of np.ndarray, so it can be used in the same way as a numpy array.
    """

    broadcast = np.iinfo(np.int64).max  # special value to indicate broadcasting along this axis

    def __new__(cls, data: Iterable[int]):
        """Create a shape object from a sequence of integers"""
        data = np.array(data, dtype=int)
        obj = np.ma.masked_equal(data, value=Shape.broadcast, copy=False)
        obj.set_fill_value(1)
        obj.setflags(write=False)
        return obj.view(cls)

    #
    def __eq__(self, other):
        """Returns True is all elements match, including the broadcast elements"""
        return all(super().__eq__(other))

    def __repr__(self):
        return str(self)

    def writable_from_np(self, other: shape_like) -> bool:
        """Check if an Array of shape `self` can be written to from an np.ndarray of shape `other`

        Returns true if all elements:
         - are equal or
         - are 1 in `other`
        """
        return all(s == o or o == 1 for s, o in zip(self, other))

    def writable_to(self, other: shape_like) -> bool:
        """Check if an Array or np.ndarray of shape `other` can be written to an Array of shape `self`

        Returns true if all elements:
         - are equal or
         - are masked (broadcast) in `self`
        """
        return all(super().__eq__(other) | np.ma.getmask(self))


class ax_:  # noqa. A special class name is ok for this special class
    """A placeholder for the axis argument in functions that operate along an axis.

    This object can be used in [] indexing to specify the axis along which an operation should be performed.
    For example:

        a[ax_[3], 5:6]

    is equivalent to:

        a[:, :, :, 5:6, ...]
    """

    def __init__(self, axis: Union[int, Iterable[int]]):
        self.axis = tuple(axis) if isinstance(axis, Iterable) else (axis,)

    def generate(self, slices, ndim: int):
        all_slices = [slice(None) for _ in range(ndim)]
        for i, a in enumerate(self.axis):
            all_slices[a] = slices[i]
        return tuple(all_slices)


def box(*, start: shape_like, stop: Optional[shape_like]) -> tuple[slice, ...]:
    """Create a tuple of slices that selects a block of an array.

    Args:
        start: The start position of the block.
        stop: The end position of the block.
    """
    return tuple(slice(f, l) for f, l in zip(start, stop))


def slices_to_pos(
    slices: Union[slice_entry, Iterable[Union[slice_entry, ax_]]], start_pos: shape_like, end_pos: shape_like
) -> tuple[NDArray[int], NDArray[int]]:
    """Convert a tuple of slices to start and end position

    This function processes integer indices, slices with positive, negative and None entries, and ax_ objects.
    """
    ndim = len(start_pos)
    if not isinstance(slices, Iterable):
        # convert single slice or index to tuple
        slices = (slices,)
    elif isinstance(slices[0], ax_):
        # if first entry is an ax_ object, generate full slices
        slices = slices[0].generate(slices[1:], ndim)

    slice_start = np.array(start_pos)
    slice_stop = np.array(end_pos)
    for d, s in enumerate(slices):
        if isinstance(s, slice):
            if s.step is not None and s.step != 1:
                raise NotImplementedError("Slices with step != 1 are not supported")
            slice_start[d] = _process_index(s.start, end_pos=end_pos[d], default=start_pos[d])
            slice_stop[d] = _process_index(s.stop, end_pos=end_pos[d], default=end_pos[d])
        elif s is None:
            # in numpy this is used as a shortcut to add a new axis along which to broadcast
            raise NotImplementedError("None slices are not supported")
        else:
            slice_start[d] = _process_index(s, end_pos=end_pos[d], default=start_pos[d])
            slice_stop[d] = slice_start[d] + 1

    return slice_start, slice_stop


def _process_index(index: Optional[SupportsIndex], end_pos: SupportsIndex, default: SupportsIndex) -> SupportsIndex:
    if index is None:
        return default
    if (ii := int(index)) < 0:
        return ii + int(end_pos)
    return index


def pos_to_slices(start_pos: shape_like, end_pos: shape_like) -> tuple[slice, ...]:
    """Convert start and end position to slices"""
    return tuple(slice(s, e) for s, e in zip(start_pos, end_pos))
