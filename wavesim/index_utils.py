from typing import Iterable, Union, Optional, SupportsIndex, Sequence

import numpy as np

shape_like = Sequence[int]
slice_entry = Union[slice, SupportsIndex]
indexing_type = Union["ax_", slice_entry, Iterable[slice_entry]]


class Shape(np.ma.MaskedArray):
    """A type for array shapes

    This type is used to represent the shape of an array. It is a subclass of np.ndarray, so it can be used in the same way as a numpy array.
    """

    broadcast = np.iinfo(np.int64).max  # special value to indicate broadcasting along this axis

    def __new__(cls, data: shape_like):
        """Create a shape object from a sequence of integers"""
        data = [int(d) if not np.ma.is_masked(d) else Shape.broadcast for d in data]
        obj = np.ma.masked_values(data, value=Shape.broadcast)
        obj.set_fill_value(1)
        obj.setflags(write=False)
        return obj.view(cls)

    #
    def __eq__(self, other):
        """Returns True is all elements match, including the broadcast elements"""
        return np.all(super().__eq__(other))

    def __repr__(self):
        return str(self)

    def writable_from_np(self, other: shape_like) -> bool:
        """Check if an Array of shape `self` can be written to from a np.ndarray of shape `other`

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
    The ax_ object takes one or more axes as argument, followed by an indexing expression along those axes.
    All other axes in the indexing expression are treated as ``:``
    For example:

        data[ax_(3, 6)[5:6, :]]

    is equivalent to:

        data[:, :, :, 5:6, :, :, 0, ...]
    """

    def __init__(self, *axes):
        self.axes = tuple(axes)
        self.slices = None

    def __getitem__(self, slices: indexing_type):
        self.slices = slices
        return self

    def generate(self, ndim: int):
        all_slices = ()
        if not isinstance(self.slices, Iterable):
            self.slices = (self.slices,)
        for a, s in zip(self.axes, self.slices):
            # append ':' slices until reaching the axis
            all_slices += (slice(None),) * (a - len(all_slices))
            # append the stored slice
            all_slices += (s,)

        # append ':' slices for the remaining axes
        all_slices += (slice(None),) * (ndim - len(all_slices))
        return all_slices


def slices_to_pos(slices: indexing_type, start_pos: Shape, end_pos: Shape) -> tuple[Shape, Shape]:
    """Convert a tuple of slices to start and end position

    This function processes integer indices, slices with positive, negative and None entries, and ax_ objects.
    """
    ndim = len(start_pos)
    if isinstance(slices, ax_):
        slices = slices.generate(ndim)
    elif not isinstance(slices, Iterable):
        # convert single slice or index to tuple
        slices = (slices,)

    slice_start = np.ma.array(start_pos, copy=True)
    slice_stop = np.ma.array(end_pos, copy=True)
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

    return Shape(slice_start), Shape(slice_stop)


def _process_index(index: Optional[SupportsIndex], end_pos: SupportsIndex, default: SupportsIndex) -> SupportsIndex:
    if index is None:
        return default
    if (ii := int(index)) < 0:
        return ii + int(end_pos)
    return index


def box(start: shape_like, stop: shape_like) -> tuple[slice, ...]:
    """Create a tuple of slices that selects a block of an array.

    Args:
        start: The start position of the block.
        stop: The end position of the block.
    """
    return tuple(
        slice(f, l) if not (np.ma.is_masked(f) or np.ma.is_masked(l)) else slice(0, 1) for f, l in zip(start, stop)
    )
