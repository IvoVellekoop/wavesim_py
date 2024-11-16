from typing import Sequence, SupportsIndex
import numpy as np
from numpy.typing import NDArray

from .array import Array, multiply, divide, copy, empty_like, zeros_like, fft, ifft
from .index_utils import ax_, shape_like
from .numpyarray import NumpyArray
from .blockarray import BlockArray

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
    if not x.is_full:
        copy(x, out=out)
        x = out
    axes = tuple(range(x.ndim))
    fft(x, axes=axes, out=out)
    multiply(out, kernel, out=out)
    ifft(out, axes=axes, out=out)


def deconvolve(x: Array, kernel: Array, *, out: Array):
    if kernel is out:
        raise ValueError("The output array must be different from the kernel")
    if not x.is_full:
        copy(x, out=out)
        x = out
    axes = tuple(range(x.ndim))
    fft(x, axes=axes, out=out)
    divide(out, kernel, out=out)
    ifft(out, axes=axes, out=out)


#
# def split(x: Array, *, axis: int, positions: Iterable[int]) -> BlockArray:
#     """Split the array along the specified axis
#
#     This function returns (writable) views of the data. The original data is not copied.
#
#     Args:
#         x: Array to split
#         axis: axis along which to split
#         positions: positions at which to split.
#     Returns:
#         BlockArray array containing the parts of ``a`` as blocks.
#         The ``blocks`` attribute will be a have the same number of dimensions
#         as the original array, with all axes having size 1, except for the specified axis. The length of that
#         axis depends on the number of parts in the split array, which ranges from 0 to len(positions)+1.
#     """
#     parts = []
#     start = x.pos[axis]
#     base_slices = (slice(None),) * axis
#     for end in chain(positions, (x.pos[axis] + x.shape[axis],)):
#         slices = base_slices + (slice(start, end),)
#         part = x[slices]
#         if part is not None:
#             parts.append(part)
#         start = end
#
#     blocks = reshape_axis(np.array(parts, dtype=object), ndim=x.ndim, axis=axis)
#     raise NotImplementedError("Implement the boundaries parameter")
#     return BlockArray(blocks)


def combine(x: BlockArray) -> NumpyArray:
    """Concatenates a BlockArray into a single array"""
    return NumpyArray(x.gather())


def partition(x: Array, n_domains: shape_like, copy: bool = False) -> BlockArray:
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
        positions = np.cumsum((smaller_size + 1,) * larger_count + (smaller_size,) * smaller_count)
        boundaries.append(positions[:-1])

    return BlockArray(x, boundaries=boundaries, copy=copy)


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
    blocks = np.array(x, dtype=object).reshape((1,) * x.ndim)
    for d, w in enumerate(widths):
        original_blocks = blocks
        if w[0] > 0:
            padding = _pad_1d(original_blocks, width=w[0], axis=d, left=True, mode=mode)
            blocks = np.append(padding, blocks, axis=d)
        if w[1] > 0:
            padding = _pad_1d(original_blocks, width=w[1], axis=d, left=False, mode=mode)
            blocks = np.append(blocks, padding, axis=d)

    if blocks.size == 1:
        return x

    padded = BlockArray(blocks)
    if block_array:
        return padded
    else:
        return NumpyArray(padded.gather())


def _pad_1d(blocks: NDArray[Array], width: int, axis: int, left: bool, mode: str) -> NDArray[Array]:
    padding = np.empty_like(blocks)
    for block_index, block in np.ndenumerate(blocks):
        shape = list(block.shape)
        shape[axis] = width
        if mode == "zero":
            p = zeros_like(block, shape=shape)
        else:
            p = empty_like(block, shape=shape)
            if left:
                copy(block[ax_(axis)[0]], out=p)
            else:
                copy(block[ax_(axis)[-1]], out=p)
        padding[block_index] = p
    return padding


def edges(x: Array, widths: boundary_spec, empty_as_none: bool = False) -> NDArray[Array]:
    """Returns views to all edges of the array with the specified widths.

    Args:
        x: Array to extract the edges from
        widths: widths of the edges along each dimension.
        empty_as_none: If True, return None for empty edges. Otherwise, return an zero-sized array.
    Returns:
        x.ndim × 2 object array views of the edges of the array
    """
    widths = np.full(shape=(x.ndim, 2), fill_value=widths) if np.isscalar(widths) else np.asarray(widths)
    retval = np.empty((x.ndim, 2), dtype=object)
    for d, w in enumerate(widths):
        # Note: need special case for w[1]==0, because [-0:] does not work
        retval[d, 0] = x[ax_(d)[: w[0]]] if w[0] != 0 or not empty_as_none else None
        retval[d, 1] = x[ax_(d)[-w[1] :]] if w[1] != 0 else (x[ax_(d)[-1:-1]] if not empty_as_none else None)

    return retval


def block_edges(x: Array, widths: boundary_spec, *, empty_as_none: bool = False) -> NDArray[Array]:
    """Similar to edges, but also extracts all internal edges of a BlockArray.

    Args:
        x: The BlockArray. A regular array is treated as a 1×1×1×... block array.
        widths: The width of the edges to extract for each dimension
        empty_as_none: If True, return None for empty edges. Otherwise, return an empty array.
    Returns:
        An array containing views for the external and internal edges of the x.
        It has dimension (*x.blocks.shape, x.ndim, 2), where the last axis contains the left and right edges.
    """
    if not isinstance(x, BlockArray):
        return np.expand_dims(edges(x, widths, empty_as_none=empty_as_none), axis=tuple(range(x.ndim)))

    all_edges = np.empty(shape=(*x.blocks.shape, x.ndim, 2), dtype=object)
    for idx, block in np.ndenumerate(x.blocks):
        e = edges(block, widths, empty_as_none=empty_as_none)
        all_edges[*idx, :, :] = e

    return all_edges
