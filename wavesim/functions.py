from itertools import chain

from wavesim.array import scalar, Array, shape_type, ax_
from wavesim.multiarray import BlockArray
from typing import Iterable, Sequence, SupportsIndex, Union
import numpy as np
from wavesim.numpyarray import NumpyArray

boundary_spec = Union[SupportsIndex, Sequence[tuple[SupportsIndex, SupportsIndex]]]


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


def scale(alpha: scalar, a: Array, *, offset: scalar = 0.0, out: Array):
    """Computes α·a + offset"""
    assert a.pos == out.pos
    assert a.shape == out.shape
    Array.scale(alpha, a, offset, out)


def matmul(matrix: Array, x: Array, axis: int, *, out: Array):
    """Matrix multiplication with specified matrix along specified axis
    Args:
        matrix: matrix (N × Μ) to multiply with
        x: input data
        axis: axis along which to multiply. The dimension of this axis must match the number of columns in the matrix (Μ)
        out: output array. The shape of this array must match the input array, except for the specified axis, which will have size N
    Returns:
        The result of the matrix multiplication, with the specified axis now having size N
    """
    assert matrix.shape[1] == x.shape[axis]
    assert out.shape == x.shape[:axis] + (matrix.shape[0],) + x.shape[axis + 1 :]
    Array.matmul(matrix, x, axis, out)


def mix(alpha: scalar, a: Array, beta: scalar, b: Array, *, out: Array):
    """Computes α·a + β·b
    This is the only function that can combine sparse and non-sparse data.
    """
    assert a.pos == b.pos == out.pos
    assert a.shape == b.shape == out.shape
    if a is None or b is None or out is None:
        raise ValueError("Argument cannot be None")

    Array.mix(alpha, a, beta, b, out)


def copy(a: Array, out: Array):
    Array.copy(a, out)


def inner_product(a: Array, b: Array) -> complex:
    """Computes the inner product of two arrays (squashed to vectors)

    The multi-dimensional arrays are flattened before computing the inner product..
    The inner product is linear in the second argument (b), and conjugate-linear in the first argument (a).
    When a is b, the result is guaranteed to be real.
    """
    assert a.pos == b.pos
    assert a.shape == b.shape
    return Array.inner_product(a, b)


def add(a: Array, b: Array, *, out: Array):
    """Computes a + b"""
    mix(1.0, a, 1.0, b, out=out)


def subtract(a: Array, b: Array, *, out: Array):
    """Computes a - b"""
    mix(1.0, a, -1.0, b, out=out)


def convolve(x: Array, kernel: Array, *, out: Array):
    """Computes the convolution x * y through a fast convolution.

    out = F⁻¹(F(x) · F(y))
    """
    if kernel is out:
        raise ValueError("The output array must be different from the kernel")
    if x is not out:
        Array.copy(x, out)
    out.fft()
    multiply(out, kernel, out=out)
    out.ifft()


def deconvolve(x: Array, kernel: Array, *, out: Array):
    if kernel is out:
        raise ValueError("The output array must be different from the kernel")
    if x is not out:
        copy(x, out)
    out.fft()
    divide(out, kernel, out=out)
    out.ifft()


def multiply(a: Array, b: Array, out: Array):
    """Element-wise multiplication."""
    assert a.pos == b.pos == out.pos
    assert a.shape == b.shape == out.shape
    Array.multiply(a, b, out)


def divide(a: Array, b: Array, out: Array):
    """Element-wise multiplication."""
    assert a.pos == b.pos == out.pos
    assert a.shape == b.shape == out.shape

    Array.divide(a, b, out)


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
        axis depends on the number of parts in the splitted array, which ranges from 0 to len(positions)+1.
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
    return BlockArray(blocks)


def combine(x: BlockArray) -> NumpyArray:
    """Concatenates a BlockArray into a single array"""
    return NumpyArray(x.gather(), copy=False)


def partition(x: Array, n_domains: shape_type) -> BlockArray:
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
        return NumpyArray(retval.gather(), pos=x_moved.pos, copy=False)
    else:
        return retval


def _pad_axis(blocks: np.ndarray, axis: int, widths: tuple[int, int], mode: str) -> np.ndarray:
    """Pad the side of the blocks along the specified axis"""
    x: Array = blocks[1]
    if x is None:
        return blocks
    shape = np.asarray(x.shape)
    pos = np.asarray(x.pos)
    if widths[0] > 0:
        shape[axis] = widths[0]
        pos[axis] = x.pos[axis] - widths[0]
        if mode == "zero":
            blocks[0] = x.factory().new(0, shape=shape, pos=pos)
        else:
            blocks[0] = x.factory().new(None, shape=shape, pos=pos)
            copy(x[ax_(axis), None], out=blocks[0])
    if widths[1] > 0:
        pos[axis] = x.end_pos[axis]
        shape[axis] = widths[1]
        if mode == "zero":
            blocks[2] = x.factory().new(0, shape=shape, pos=pos)
        else:
            blocks[2] = x.factory().new(None, shape=shape, pos=pos)
            copy(x[ax_(axis), -1], blocks[2])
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
    return sum([(x[ax_(d), : widths[d, 0]], x[ax_(d), -widths[d, 1] :]) for d in range(len(widths))], ())
