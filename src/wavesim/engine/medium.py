from typing import Iterable, Sequence, Callable
import numpy as np
from numpy.typing import NDArray
from scipy.fft import next_fast_len
from wavesim.engine.array import Array, Backend
from wavesim.engine.blockarray import BlockArray, block_map
from wavesim.engine.cupyarray import CupyArray
from wavesim.engine.numpyarray import NumpyArray
from wavesim.engine.functions import boundary_spec


def linear_ramp_absorption(left: Array, right: Array, margin: int, backend: Backend):
    """Default boundary profile

    This function is applied *after* converting the permittivity to 1-V.
    First interpolates the values at the edge of the original array to the outer edge of the padding,
    so that the absorption profile is applied to a smooth transition of values, rather than a sudden jump at the edge of the original array.
    Next, linearly tapers the values at the edge towards 0 (corresponding to maximum absorption),
    creating an absorbing boundary with a linear absorption profile, which can help to reduce reflections from the boundaries.
    """
    # get the boundary values and the widths of the left and right edges (excluding the margin)
    # left/right_value use slice indexing to ensure a slice is returned (rather than a scalar) even for 1D arrays
    left_width = left.shape[0] - margin
    right_width = right.shape[0] - margin
    left_value = left[-margin : left.shape[0] - margin + 1]
    right_value = right[margin - 1 : margin]
    ndim = right.ndim

    # linearly interpolate from rightmost value to leftmost value (across array bounds)
    # the taper covers the range between the marins (so the endpoints 0 and 1 are excluded)
    interpolation_taper = np.linspace(0.0, 1.0, left_width + right_width + 1, endpoint=False)[1:]
    interpolation_taper = backend.allocate(interpolation_taper).roll_axis(1, ndim)

    # store first part of the interpolated pixels at the right edge, and second part at the left edge
    right_value.lerp(left_value, interpolation_taper[:right_width], out=right[margin:])
    right_value.lerp(left_value, interpolation_taper[right_width:], out=left[:-margin])

    # linearly taper the values at the edge towards 0
    # todo: check if the modified linear profile (with 0.21, 0.66) indeed gives better results
    for x, flip in ((left[:-margin], False), (right[margin:], True)):
        width = x.shape[0]
        absorption_taper = (np.arange(1, width + 1) - 0.21) / (width + 0.66)
        if flip:
            absorption_taper = absorption_taper[::-1]
        absorption_taper = backend.allocate(absorption_taper).roll_axis(1, ndim)
        x.multiply(absorption_taper, out=x)


class Medium:
    def __init__(
        self,
        permittivity: Array | np.ndarray,
        *,
        pixel_size: float | Iterable[float],
        backend: Backend,
        boundary_widths: boundary_spec = 32,
        periodic: bool | Sequence[bool] | NDArray[np.bool_] | None = None,
        boundary_function: Callable | str | Sequence[Callable | str] = linear_ramp_absorption,
        flexible_widths: bool = True,
        boundary_strength: float = 1.0,
        center_radius_override: tuple[complex, float] | None = None,
    ):
        """Represents the medium in which the wave propagates, including the permittivity distribution and the absorbing boundaries.

        Args:
            permittivity: The relative permittivity distribution of the medium (refractive index squared).
            boundaries: The specifications for the absorbing boundaries to apply to the medium.
            pixel_size: The size of each pixel in the medium. This can be a single float if the pixel size is the same in all dimensions, or an iterable of floats specifying the pixel size for each dimension.
            backend: The backend to use for allocating arrays and performing computations.
            center_radius_override: An optional override for the center and radius of the minimum enclosing circle used for scaling the medium.
                If None (default), these values are computed from the permittivity distribution. This is used for testing purposes to create specific scenarios.
        """
        # extend all inputs to the number of dimensions
        self.ndim = permittivity.ndim
        self.boundary_widths = np.zeros((self.ndim, 2), dtype=np.int64)
        self.boundary_widths[:, :] = np.atleast_1d(boundary_widths)
        self.periodic = np.zeros(self.ndim, dtype=bool)
        self.periodic[:] = (
            np.atleast_1d(periodic) if periodic is not None else np.all(self.boundary_widths == 0, axis=-1)
        )
        self.periodic = tuple(self.periodic)
        self.boundary_widths[self.periodic,] = 0  # ensure periodic boundaries have zero width

        self.boundary_function = np.empty(self.ndim, dtype=object)
        self.boundary_function[:] = np.atleast_1d(np.asarray(boundary_function))
        self.pixel_size = tuple(pixel_size) if isinstance(pixel_size, Iterable) else (pixel_size,) * self.ndim
        self.flexible_widths = bool(flexible_widths)
        self.boundary_strength = float(boundary_strength)
        self.backend = backend
        self.center_radius_override = center_radius_override
        self.roi_shape = permittivity.shape
        self.ndim = len(self.roi_shape)
        self.backend = backend
        self.scaling_applied = False  # to be set by '_scale' method
        self.full_shape, self.roi_slices = _compute_padded_widths(
            self.roi_shape, self.boundary_widths, self.flexible_widths, self.periodic
        )

        # place the array in the proper backend don't apply the absorbing boundaries yet
        # scaling and application of the absorbing boundaries is done in the '_scale' method
        self.permittivity = backend.allocate(None, self.full_shape, is_complex=True)
        permittivity_roi = self.permittivity[self.roi_slices]
        permittivity_roi.copy_from(permittivity)
        if center_radius_override is None:
            center, radius = enclosing_circle(permittivity_roi, enforce_gain_free=True)
            radius = np.maximum(radius, self.boundary_strength)
        else:
            center, radius = center_radius_override  # todo: not tested
        self._center = center
        self._radius = radius
        self.scale = 0.0  # will be set in the '_scale' method
        self.shift = 0.0j  # will be set in the _scale method

    def coordinates_f(self, dim):
        """Returns the Fourier-space coordinates along the specified dimension"""
        coord = 2 * np.pi * np.fft.fftfreq(self.full_shape[dim], self.pixel_size[dim])
        return np.expand_dims(coord, axis=tuple(i for i in range(self.ndim) if i != dim))

    def coordinates(self, dim, coordinate_type: str = "linear", crop: bool = True):
        """Returns the real-space coordinates along the specified dimension, starting at 0
        todo: allow returning roi-cropped coordinates.
        """
        x = self.pixel_size[dim] * np.arange(self.full_shape[dim])
        if coordinate_type == "periodic":  # todo: not tested
            x -= self.pixel_size[dim] * (self.full_shape[dim] // 2)
            x = np.fft.ifftshift(x)
        elif coordinate_type == "centered":  # todo: not tested
            x -= self.pixel_size[dim] * (self.full_shape[dim] // 2)
        elif coordinate_type == "linear":
            pass
        else:
            raise ValueError(f"Unknown type {coordinate_type}")

        # shift to the correct axis and return
        retval = np.expand_dims(x, axis=tuple(i for i in range(self.ndim) if i != dim))
        if crop:
            retval = retval[self.roi_slices]
        return retval

    def _scale(
        self, base_scale: complex, pre_multiplier: float, for_vector_field: bool = False
    ) -> tuple[complex, complex]:
        """Applies scaling, shift and absorbing boundaries to the stored permittivity.

        This function modifies the permittivity in-place to apply the shift and scale, and returns the scale and shift that were applied.
        It should be called exactly once during the initialization of the domain, after the absorbing boundaries have been applied.

        Args:
            base_scale: The desired bound for the norm of V after scaling.
                This is a complex number, with the absolute value < 1, and the imaginary part should be chosen
                to ensure the operator is accretive after scaling.
            pre_multiplier: A pre-multiplier to apply to the permittivity before calculating the scale and shift.
                This is used to account for the k0² factor in the potential.
                Note that this multiplication is not actually applied to the permittivity,
                but only accounted for in the scale factor that is returned.
            for_vector_field: If True, adds a leading singleton dimension to the permittivity to allow broadcasting over vector components.
                This is used for Maxwell's equations, where the permittivity is applied to a vector field.
        Returns:
            scale: The scale that was applied to the permittivity.
            shift: The shift that was applied to the permittivity.
        """
        if self.scaling_applied:
            raise ValueError("Scale has already been set. This method should only be called once.")
        self.scaling_applied = True

        # Apply shift and scale.
        self.scale = base_scale / self._radius
        self.shift = self.scale * self._center + 1.0
        permittivity_roi = self.permittivity[self.roi_slices]
        permittivity_roi.scale(-self.scale, offset=self.shift, out=permittivity_roi)  # 1-V_scat

        # then apply the absorbing boundaries to the permittivity
        margin = 1  # overlap of 1 pixel is needed for the boundary function to work correctly
        for fn, w, roi_slice in zip(self.boundary_function, self.boundary_widths, self.roi_slices):
            if sum(w) > 0:
                left = self.permittivity[: roi_slice.start + margin]
                right = self.permittivity[roi_slice.stop - margin :]
                fn(left, right, margin, backend=self.backend)
            self.permittivity = self.permittivity.roll_axis()

        # we skipped multiplying the permittivity by the pre_multiplier, so we need to divide the scale by it to compensate
        self.scale /= pre_multiplier

        # add leading singleton dimension for broadcasting over vector components
        if for_vector_field:
            self.permittivity = self.permittivity.roll_axis(0, ndim=self.permittivity.ndim + 1)
        return self.scale, self.shift

    def apply(self, x: Array, /, *, out: Array):
        """Applies the operator B=1-V."""
        self.permittivity.multiply(x, out=out)


def _compute_padded_widths(
    shape: tuple[int, ...], widths: NDArray[np.integer], flexible_widths: bool, periodic: tuple[bool, ...]
) -> tuple[tuple[int, ...], tuple[slice, ...]]:
    """Computes the widths of the array including the boundaries

    If `flexible_widths` is True, the widths of non-periodic boundaries are increased to a product of small prime factors to enable efficient FFTs.
    """
    padded_widths = np.asarray(shape, dtype=np.int64) + widths.sum(axis=-1)
    if flexible_widths:  # todo: not tested
        original_padded_widths = padded_widths.copy()
        for d in range(len(padded_widths)):
            if not periodic[d]:
                padded_widths[d] = next_fast_len(padded_widths[d])
        extra_padding = padded_widths - original_padded_widths
    else:
        extra_padding = np.zeros_like(padded_widths)

    # Compute the slices for the original array (the ROI)
    p_left = widths[:, 0] + extra_padding // 2
    p_right = padded_widths - widths[:, 1] - (extra_padding + 1) // 2
    roi_slices = tuple(slice(l, r) for l, r in zip(p_left, p_right))

    return tuple(padded_widths), roi_slices


def enclosing_circle(x: Array, enforce_gain_free=False) -> tuple[complex, float]:
    """Computes a circle enclosing all complex values in the array

    todo: remove from Array class

    The circle does not need to be the smallest enclosing circle.
    It just should be large enough to contain all values:

    max ``|x-c|`` ≤ r

    Arguments:
        enforce_gain_free: When True, this check if the real part of the array elements is non-negative.
            If not, raises an error.

    Returns:
        (c:complex, r:float) the center and radius of the circle
    """
    if not isinstance(x, NumpyArray) and not isinstance(x, CupyArray):
        raise NotImplementedError(f"enclosing_circle not implemented for {x.__class__}")

    # we could convert this to a kernel to avoid
    # memory allocation in the last step.
    # however, since this is only done once, before
    # other data is allocated,
    # it is probably not worth the effort.
    r_min = x.d.real.min()
    r_max = x.d.real.max()
    i_min = x.d.imag.min()
    i_max = x.d.imag.max()
    if enforce_gain_free and i_min < 0:
        raise ValueError("Imaginary part of the array musts be non-negative.")

    c = (r_min + r_max) / 2 + 1j * (i_min + i_max) / 2
    r = abs(x.d - c).max()
    return complex(c), float(r)


def enclosing_circle_blocked(
    x: BlockArray, enforce_gain_free=False
) -> tuple[NDArray[np.complex128], NDArray[np.float64]]:
    """Blocked version of enclosing_circle, which can be used for large arrays that do not fit in memory.

    This function computes the enclosing circle for each block.
    """
    c = np.empty(x.blocks.shape, dtype=np.complex128)
    r = np.empty(x.blocks.shape, dtype=np.float64)
    for idx, block in np.ndenumerate(x.blocks):
        c[idx], r[idx] = enclosing_circle(block, enforce_gain_free=enforce_gain_free)  # type: ignore

    return c, r
