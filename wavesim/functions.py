from itertools import chain
from typing import Iterable, Sequence, SupportsIndex

import numpy as np
from numpy.typing import NDArray

from wavesim.array import Array, multiply, divide, copy, mix
from wavesim.index_utils import ax_, shape_like
from wavesim.multiarray import BlockArray
from wavesim.numpyarray import NumpyArray

boundary_spec = SupportsIndex, Sequence[tuple[SupportsIndex | SupportsIndex]]


def reshape_axis(array: np.ndarray, *, ndim: int, axis: int):
    """Reshapes a 1-D array to an n-dimensional array
    Args:
        array: 1-D array to reshape
        ndim: number of dimensions of the output array
        axis: axis along which to store the data in the output array

    Returns:
        an n-dimensional array with the data stored along the specified axis
    """
    assert array.ndim == 1
    shape = (1,) * axis + (array.size,) + (1,) * (ndim - axis - 1)
    return array.reshape(shape)


def convolve(x: Array, kernel: Array, *, out: Array):
    """Computes the convolution x * y through a fast convolution.

    out = F⁻¹(F(x) · F(y))
    """
    if kernel is out:
        raise ValueError("The output array must be different from the kernel")
    if x is not out:
        copy(x, out=out)
    out.fft()
    multiply(out, kernel, out=out)
    out.ifft()


def deconvolve(x: Array, kernel: Array, *, out: Array):
    if kernel is out:
        raise ValueError("The output array must be different from the kernel")
    if x is not out:
        copy(x, out=out)
    out.fft()
    divide(out, kernel, out=out)
    out.ifft()


def split(x: Array, *, axis: int, positions: Iterable[int]) -> BlockArray:
    """Split the array along the specified axis

    This function returns (writable) views of the data. The original data is not copied.

    Args:
        x: Array to split
        axis: axis along which to split
        positions: positions at which to split. This is the absolute position (not relative to self.pos)
    Returns:
        BlockArray array containing the parts of ``a`` as blocks.
        The ``blocks`` attribute will be a have the same number of dimensions
        as the original array, with all axes having size 1, except for the specified axis. The length of that
        axis depends on the number of parts in the split array, which ranges from 0 to len(positions)+1.
    """
    parts = []
    start = x.pos[axis]
    base_slices = (slice(None),) * axis
    for end in chain(positions, (x.pos[axis] + x.shape[axis],)):
        slices = base_slices + (slice(start, end),)
        part = x[slices]
        if part is not None:
            parts.append(part)
        start = end

    blocks = reshape_axis(np.array(parts, dtype=object), ndim=x.ndim, axis=axis)
    raise NotImplementedError("Implement the boundaries parameter")
    return BlockArray(blocks)


def combine(x: BlockArray) -> NumpyArray:
    """Concatenates a BlockArray into a single array"""
    return NumpyArray(x.gather(), copy=False)


def partition(x: Array, n_domains: shape_like) -> BlockArray:
    """Split a 3-D array into a 3-D set of sub-arrays of approximately equal sizes.
    Returns the subarrays as a BlockArray.
    """
    boundaries = []
    for d, n in enumerate(n_domains):  # iterate over the dimensions of the domain splitting
        length = x.shape[d]
        if not (1 <= n <= length):
            raise ValueError(f"Number of domains {n} must be between 1 and the length of the array {length}")

        smaller_size = length // n
        larger_count = length % n
        smaller_count = n - larger_count
        positions = np.cumsum((x.pos[d],) + (smaller_size + 1,) * larger_count + (smaller_size,) * smaller_count)
        boundaries.append(positions)

    return BlockArray(x, boundaries=boundaries)


def pad(x: Array, widths: boundary_spec, mode: str = "zero", block_array: bool = False) -> Array:
    """Pad the array with the specified widths along each dimension

    The padded array is shifted by the padding width, so that the `pos` of the padded data is equal to the `pos` of the input.

    Args:
        x: Array to pad
        widths: sequence of (before, after) padding width along each dimension, or an integer to use the same padding for all edges
        mode: padding mode ('zero' or 'edge')
        block_array:
            if True, return a BlockArray with the padded data. The original data is not copied.
            The dtype and Array class for the edges are copied from 'x'
            if False, return a new Array with the padded data. The original data is copied.
            The dtype and Array class are copied from 'x'
    Returns:
        A new Array with the padded data
    """
    if len(widths) != x.ndim:
        raise ValueError("Number of widths must match the number of dimensions of the data array")

    # create a numpy array holding all the blocks, and add padding to the boundary coordinates
    widths = np.full(shape=(x.ndim, 2), fill_value=widths) if np.isscalar(widths) else np.asarray(widths)
    blocks = np.empty((3,) * x.ndim, dtype=object)
    x_moved = x.move(widths[:, 0])
    blocks[(1,) * x.ndim] = x_moved
    boundaries = tuple((p, p + w[0], e + w[0], e + w[0] + w[1]) for p, e, w in zip(x.pos, x.end_pos, widths))

    for axis in range(x.ndim):
        blocks = np.apply_along_axis(_pad_axis, axis, blocks, axis, widths[axis], mode)

    retval = BlockArray.simplified(blocks, boundaries=boundaries)
    if not block_array and isinstance(retval, BlockArray):
        # todo: let the BlockArray determine the backend to collapse to
        return NumpyArray(retval.gather(), pos=retval.pos, copy=False)
    else:
        return retval


def _pad_axis(blocks: NDArray[Array], axis: int, widths: tuple[int, int], mode: str) -> Sequence[Array]:
    """Pad the side of the blocks along the specified axis"""
    x: Array = blocks[1]  # noqa. Type checker cannot recognize that this is an Array and not a slice
    if x is None:
        return blocks
    shape = np.array(x.shape)
    pos = np.array(x.pos)
    if widths[0] > 0:
        shape[axis] = widths[0]
        pos[axis] = x.pos[axis] - widths[0]
        if mode == "zero":
            blocks[0] = zero_like(x, shape=shape, pos=pos)
        else:
            blocks[0] = empty_like(x, shape=shape, pos=pos)
            start = x.pos[axis]
            copy(x[ax_(axis)[start]], out=blocks[0])
    if widths[1] > 0:
        pos[axis] = x.end_pos[axis]
        shape[axis] = widths[1]
        if mode == "zero":
            blocks[2] = zero_like(x, shape=shape, pos=pos)
        else:
            blocks[2] = empty_like(x, shape=shape, pos=pos)
            copy(x[ax_(axis)[-1]], out=blocks[2])
    return blocks


def edges(x: Array, widths: boundary_spec) -> tuple[Array, ...]:
    """Returns views to all edges of the array with the specified widths.

    Args:
        x: Array to extract the edges from
        widths: widths of the edges along each dimension.
    Returns:
        tuple of views of the edges of the array
    """
    widths = np.full(shape=(x.ndim, 2), fill_value=widths) if np.isscalar(widths) else np.asarray(widths)
    left = [x[ax_(d)[: widths[d, 0]]] for d in range(len(widths))]
    right = [x[ax_(d)[-widths[d, 1] :]] for d in range(len(widths))]
    return sum(zip(left, right), ())


def clone(x: Array) -> Array:
    """Clone the array"""
    out = empty_like(x)
    copy(x, out=out)
    return out


def new_like(x: Array, data, **kwargs) -> Array:
    """Create an new array with the same parameters as the input, and initialize it with 'data'

    Args:
        x: Array to copy the parameters from
        data: data to initialize the array with
        kwargs: optional parameters to change in the new array, such as shape or pos
    """
    return x.factory().new(data, **kwargs)


def empty_like(x: Array, **kwargs) -> Array:
    """Create an empty (non-initialized) array with the same parameters as the input.

    Args:
        x: Array to copy the parameters from
        kwargs: optional parameters to change in the new array, such as shape or pos
    """
    return new_like(x, None, **kwargs)


def zero_like(x: Array, **kwargs) -> Array:
    """Create a zero-filled array with the same shape and dtype as the input.

    Args:
        x: Array to copy the parameters from
        kwargs: optional parameters to change in the new array, such as shape or pos
    """
    return new_like(x, 0, **kwargs)
