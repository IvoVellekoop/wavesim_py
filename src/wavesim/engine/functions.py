from typing import Callable, Sequence, SupportsIndex
import numpy as np
from scipy.fft import next_fast_len
from numpy.typing import NDArray

from wavesim.engine.array import Array, Backend
from wavesim.engine.blockarray import block_shape, block_iter

boundary_spec = Sequence[tuple[int, int]] | Sequence[int] | int | NDArray[np.integer]


class BoundarySpecs:
    """Class to hold the boundary specifications for padding and periodicity

    The boundary specifications include the widths of the boundaries along each dimension,
    whether the boundaries are periodic, and the padding function to use for non-periodic boundaries.
    The widths can be specified as:

        - a single integer (same padding along all axes)
        - a sequence of integers (different padding along each axis, but same on both sides)
        - a sequence of tuples of integers (different padding on each side of each axis)

    The periodicity can be specified as a sequence of booleans (one for each dimension).
    When absent, it is assumed that all boundaries with zero widths are periodic.

    Args:
        widths: The widths of the boundaries along each dimension.
        periodic: A sequence of booleans indicating whether the boundaries along each dimension are periodic.
            If None, all boundaries with zero widths are assumed to be periodic.
        padding_function: The function to use for padding non-periodic boundaries. For built-in functions, see `pad_zero_pad` and `pad_linear_absorption`.
            A different function can be specified for each dimension by providing a sequence of functions.
        flexible_widths: If True, the widths of non-periodic boundaries can be automatically increased to enable an efficient fft.
        ndim: Number of dimensions. Only needed if widths, periodic, and padding_function are scalars.
        arguments: Additional arguments to pass to the padding function.
            This can be used to specify parameters for the padding function, such as the strength of the absorption in `pad_linear_absorption`.
    """

    def __init__(
        self,
        widths: boundary_spec,
        *,
        periodic: Sequence[bool] | bool | None = None,
        padding_function: Callable | Sequence[Callable],
        flexible_widths: bool = True,
        arguments: dict | None = None,
    ):
        w = np.atleast_1d(widths)
        p = np.atleast_1d(periodic) if periodic is not None else None
        fn = np.atleast_1d(np.asarray(padding_function))
        ndim = max((len(w), len(p) if p is not None else 0, len(fn)))

        # expand to 2D array of widths if needed, and validate the input
        self.widths = np.zeros((ndim, 2), dtype=np.int64)
        self.widths[:, :] = w

        self.periodic = np.zeros(ndim, dtype=np.bool_)
        self.periodic[:] = p if p is not None else np.all(self.widths == 0, axis=-1)
        self.widths[self.periodic] = 0  # ensure periodic boundaries have zero width

        self.padding_function = np.empty(ndim, dtype=np.object_)
        self.padding_function[:] = fn if fn.ndim > 0 else fn.item()

        self.flexible_widths = flexible_widths
        self.padding_arguments = arguments if arguments is not None else {}
        self.ndim = ndim

    def compute_padded_widths(self, shape: Sequence[int]) -> tuple[NDArray[np.integer], tuple[slice, ...]]:
        """Computes the widths of the array including the boundaries

        If `flexible_widths` is True, the widths of non-periodic boundaries are increased to a product of small prime factors to enable efficient FFTs.
        """
        if len(shape) != self.ndim and self.ndim != 1:
            raise ValueError(
                f"Shape has {len(shape)} dimensions, but BoundarySpecs have {self.widths.shape[0]} dimensions"
            )

        padded_widths = np.asarray(shape, dtype=np.int64) + self.widths.sum(axis=-1)
        if self.flexible_widths:  # todo: not tested
            original_padded_widths = padded_widths.copy()
            for d in range(len(padded_widths)):
                if not self.periodic[d % self.ndim]:
                    padded_widths[d] = next_fast_len(padded_widths[d])
            extra_padding = padded_widths - original_padded_widths
        else:
            extra_padding = np.zeros_like(padded_widths)

        # Compute the slices for the original array (the ROI)
        p_left = self.widths[:, 0] + extra_padding // 2
        p_right = padded_widths - self.widths[:, 1] - (extra_padding + 1) // 2
        roi_slices = tuple(slice(l, r) for l, r in zip(p_left, p_right))

        return padded_widths, roi_slices


def pad(
    x: Array | NDArray[np.number],
    boundary_specs: BoundarySpecs,
    *,
    out: Array | None = None,
    backend: Backend | None = None,
    is_complex=True,
    margin: int = 1,
) -> tuple[Array, tuple[slice, ...]]:
    """Pad the input array with the specified boundary conditions.

    The caller should specify an output array and/or a backend to allocate the output array.
    The backend is also passed to the padding functions, so that they can allocate temporary memory as needed.

    Args:
        x: Array data to store in the output
        out: Output array. If specified, must have size `boundary_specs.compute_padded_shape(x.shape)`.
            If missing, will be allocated automatically using the given backend..
        backend: The backend to use for allocating the output array. May also be used by the padding functions.
        is_complex: Whether the output array should have a complex data type. Ignored if `out` is specified. Defaults to True.
        margin: Extra columns of data to pass to the padding function. With the default value of 1,
            the padding function will receive the edge values of the original array,
            which is sufficient for most padding functions.
            However, some padding functions may require more data from the original array to compute the padding values,
            in which case a larger margin can be specified.
            The margin is passed to the padding function as an additional argument,
            and it is the responsibility of the padding function to use it appropriately.

    Returns:
        A tuple of the padded array and a tuple of slices that can be used to extract the original array (the ROI) from the padded array.
    """

    # compute the widths of the boundaries, and the corresponding slices for the original array (the ROI)
    padded_widths, roi_slices = boundary_specs.compute_padded_widths(x.shape)

    # allocate output array if not allready allocated by the caller
    if out is None:
        if backend is None:
            raise ValueError("Must specify `out` or a `backend` to allocate the output array.")
        out = backend.allocate(0, shape=padded_widths, is_complex=is_complex)
    else:
        if out.shape != tuple(padded_widths):
            raise ValueError(f"Output array has shape {out.shape}, but expected {tuple(padded_widths)}")

    # copy the original array to the output array
    out[roi_slices].copy_from(x)

    # apply the padding functions for each dimension
    for d, roi_slice in enumerate(roi_slices):
        if roi_slice.stop > roi_slice.start:
            fn = boundary_specs.padding_function[d % boundary_specs.ndim]
            left = out[: roi_slice.start + margin]
            right = out[roi_slice.stop - margin :]
            fn(left, right, margin, backend=backend, **boundary_specs.padding_arguments)
        out = out.roll_axis()

    return out, roi_slices


def pad_zero(left: Array, right: Array, margin: int, backend: Backend | None):
    """Pad with zeros. The output arrays are already allocated and passed as arguments."""
    pass  # no need to do anything, since the output arrays are already initialized to zero


def pad_repeat(left: Array, right: Array, margin: int, backend: Backend | None):  # todo: not tested
    """Pad by repeating the edge values. The output arrays are already allocated and passed as arguments."""
    if margin < 1:
        raise ValueError("Margin must be at least 1 for pad_repeat")
    left[:-margin] = left[-margin]
    right[margin:] = right[margin - 1]


def pad_interpolate(left: Array, right: Array, margin: int, backend: Backend | None):
    """Pad by linear interpolation between the edge values."""
    if margin < 1:
        raise ValueError("Margin must be at least 1 for pad_interpolate")
    if backend is None:
        raise ValueError("Backend must be specified for pad_interpolate")

    left_width = left.shape[0] - margin
    right_width = right.shape[0] - margin
    left_value = left[-margin : left.shape[0] - margin + 1]  # make sure it remains a slice, even in 1D
    right_value = right[margin - 1 : margin]  # make sure it remains a slice, even in 1D

    # linearly interpolate from rightmost value to leftmost value (across array bounds)
    # the taper covers the range between the marins (so the endpoints 0 and 1 are excluded)
    np_taper = np.linspace(0.0, 1.0, left_width + right_width + 1, endpoint=False)[1:]
    taper = backend.allocate(np.expand_dims(np_taper, axis=tuple(range(1, right.ndim))), is_complex=True)

    # store first part at the right edge, and second part at the left edge
    right_value.lerp(left_value, taper[:right_width], out=right[margin:])
    right_value.lerp(left_value, taper[right_width:], out=left[:-margin])


def pad_linear_absorption(
    left: Array,
    right: Array,
    margin: int,
    backend: Backend | None,
    strength: float,
    interpolate_permittivity: bool = True,
):
    """Pad with a linear absorption profile, which can help to reduce reflections from the boundaries.

    The absorption strength is determined by the `strength` parameter, which is passed as an additional argument to the padding function.
    The absorption profile is linearly increasing from 0 at the edge of the original array to `strength` at the outer edge of the padding.
    """
    if margin < 1:
        raise ValueError("Margin must be at least 1 for pad_interpolate")
    if backend is None:
        raise ValueError("Backend must be specified for pad_interpolate")

    if interpolate_permittivity:
        # first interpolate the values at the edge of the original array to the outer edge of the padding, so that the absorption profile is applied to a smooth transition of values, rather than a sudden jump at the edge of the original array.
        pad_interpolate(left, right, margin, backend)
    else:
        pad_repeat(left, right, margin, backend)

    # linearly taper the values at the edge towards 1j * strength.
    # todo: check if the modified linear profile (with 0.21, 0.66) indeed gives better results
    for x, flip in ((left[:-margin], True), (right[margin:], False)):
        width = x.shape[0]
        np_taper = (np.arange(1, width + 1) - 0.21) / (width + 0.66)
        # np_taper = np.linspace(0.0, 1.0, x.shape[0] + 1, endpoint=True)[1:]
        if flip:
            np_taper = np_taper[::-1]
        taper = backend.allocate(np.expand_dims(np_taper, axis=tuple(range(1, right.ndim))), is_complex=True)
        x.lerp(1j * strength, taper, out=x)


def edges(x: Array, widths: boundary_spec, empty_as_none: bool = False) -> NDArray[np.object_]:
    """Returns views to all edges of the array with the specified widths.

    Args:
        x: Array to extract the edges from
        widths: widths of the edges along each dimension.
        empty_as_none: If True, return None for empty edges. Otherwise, return a zero-sized array.
    Returns:
        x.ndim × 2 object array views of the edges of the array
    """
    widths = np.full(shape=(x.ndim, 2), fill_value=widths) if np.isscalar(widths) else np.asarray(widths)
    retval = np.empty((x.ndim, 2), dtype=object)
    for d, w in enumerate(widths):
        # Note: need special case for w[1]==0, because [-0:] does not work
        retval[d, 0] = x.slice_along_axis(d, slice(None, w[0])) if w[0] != 0 or not empty_as_none else None
        if w[1] != 0:
            retval[d, 1] = x.slice_along_axis(d, slice(-w[1], None))
        elif empty_as_none:
            retval[d, 1] = None
        else:
            retval[d, 1] = x.slice_along_axis(d, slice(0))

    return retval


def block_edges(x: Array, widths: boundary_spec, *, empty_as_none: bool = False) -> NDArray[np.object_]:
    """Similar to edges, but also extracts all internal edges of a BlockArray.

    Args:
        x: The BlockArray. A regular array is treated as a 1×1×1×... block array.
        widths: The width of the edges to extract for each dimension
        empty_as_none: If True, return None for empty edges. Otherwise, return an empty array.
    Returns:
        An array containing views for the external and internal edges of the x.
        It has dimension (*x.blocks.shape, x.ndim, 2), where the last axis contains the left and right edges.
    """
    all_edges = np.empty(shape=(*block_shape(x), x.ndim, 2), dtype=object)
    for block, edges_ in block_iter(x, all_edges):
        edges_[:, :] = edges(block, widths, empty_as_none=empty_as_none)

    return all_edges
