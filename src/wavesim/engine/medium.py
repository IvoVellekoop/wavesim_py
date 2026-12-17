import itertools
from typing import Iterable, Sequence, Callable, overload
import numpy as np
from numpy.typing import NDArray
from scipy.fft import next_fast_len
from wavesim.engine.array import Array, Backend, copy, scalar
from wavesim.engine.blockarray import BlockArray, block_enumerate
from wavesim.engine.cupyarray import CupyArray
from wavesim.engine.numpyarray import NumpyArray
import logging

logger = logging.getLogger(__name__)
boundary_spec = Sequence[tuple[int, int]] | Sequence[int] | int | NDArray[np.integer]


def linear_ramp_absorption(left: Array, right: Array, margin: int, boundary_strength: float, backend: Backend):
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
    for x, flip in ((left[:-margin], True), (right[margin:], False)):
        width = x.shape[0]
        absorption_taper = ((np.arange(1, width + 1) - 0.21) / (width + 0.66) - 1.0) + 1.0
        if flip:
            absorption_taper = absorption_taper[::-1]
        absorption_taper = backend.allocate(absorption_taper).roll_axis(1, ndim)
        x.lerp(boundary_strength * 1j, absorption_taper, out=x)


class Medium:
    def __init__(
        self,
        permittivity: Array | np.ndarray,
        *,
        pixel_size: float | Iterable[float],
        type: str = "scalar",
        backend: Backend,
        boundary_widths: boundary_spec = 32,
        periodic: bool | Sequence[bool] | NDArray[np.bool_] | None = None,
        boundary_function: Callable | str | Sequence[Callable | str] | NDArray[np.object_] = linear_ramp_absorption,
        flexible_widths: bool = True,
        boundary_strength: float | Sequence[float] | NDArray[np.floating] | None = None,
        boundary_strength_relative: float | Sequence[float] | NDArray[np.floating] = 0.5,
        center_radius_override: tuple[complex, float] | None = None,
        n_domains: tuple[int, ...] | None = None,
        domain_boundaries: tuple[tuple[int, ...], ...] | None = None,
        copy_data: bool = True,
    ):
        """Represents the medium in which the wave propagates, including the permittivity distribution and the absorbing boundaries.

        Args:
            permittivity: The relative permittivity distribution of the medium (refractive index squared).
            backend: The backend to use for allocating arrays and performing computations.
            boundary_widths: The width of the absorbing boundaries added to each side of the medium.
                This can be a single integer if the width is the same for all sides, an iterable of integers specifying the width for each side,
                or an ndim x 2 array specifying the width for each side of each dimension (left and right).
            pixel_size: The size of each pixel in the medium. This can be a single float if the pixel size is the same in all dimensions, or an iterable of floats specifying the pixel size for each dimension.
            type: The type of the medium. Currently supports "scalar" (scalar relative permittivity (Maxwell) or k^2/k0^2 (Helmholtz)),
                or "diagonal" (one extra trailing dimension for the diagonal elements of a 'permittivity' tensor (compressibility and densitiy sound)).
            center_radius_override: An optional override for the center and radius of the minimum enclosing circle used for scaling the medium.
                If None (default), these values are computed from the permittivity distribution. This is used for testing purposes to create specific scenarios.
            n_domains: The number of domains to divide the medium into. The domains are approximately equally sized.
                If None (default) or the empty tuple (), the medium is treated as a single domain.
            domain_boundaries: The exact position of the boundaries between domains. Can be used instead of n_domains for manual control,
                but should be avoided in general.
            copy_data: Whether to copy the permittivity array into the medium. If False, the permittivity array is used directly and may be overwritten
                when boundaries are added. For internal use only.

        Attributes:
            permittivity: The relative permittivity distribution of the medium (refractive index squared), including padding for absorbing boundaries.
                On construction, the permittivity array is not scaled yet and absorbing boundaries are not applied.
                The scaling and absorbing boundaries are applied when the medium is assigned to a Domain object.
            pixel_size: The size of each pixel in the medium.
            boundary_widths: The width of the absorbing boundaries added to each side of the medium.
            periodic: Whether the medium is periodic in each dimension.
            boundary_function: The function used to apply the absorbing boundaries.
            flexible_widths: Whether to allow flexible widths for the absorbing boundaries to optimize FFT performance.
            boundary_strength: The strength of the absorbing boundaries. May be a scalar or an array of the same shape as the extra element dimensions
                (e.g. for different polarizations or for sound with compressibility and density), which allows for different absorption strengths for different components of the field.
            center_radius_override: An optional override for the center and radius of the minimum enclosing circle used for scaling the medium.
            n_domains: The number of domains to divide the medium into.
            domain_boundaries: The exact position of the boundaries between domains.
            ndim: The number of dimensions of the medium.
            full_shape: The shape of the medium including absorbing boundaries.
            roi_shape: The shape of the region of interest (the original permittivity array) excluding absorbing boundaries.
            roi_slices: The slices used to extract the region of interest from the full permittivity array.
            element_shape: The shape of the extra trailing dimensions for diagonal permittivity tensors (if type is "diagonal").
            type: The type of the medium ("scalar" or "diagonal").
            backend: The backend used for allocating arrays and performing computations.
            blocked: Whether the medium is divided into multiple domains. If True, the medium is divided into blocks for parallel computation.
            center: The center of the minimum enclosing circle used for scaling the medium.
                This is an NDArray object of size `element_shape`, or `n_domains + element_shape` for blocked arrays.
            radius: The radius of the minimum enclosing circle used for scaling the medium. This is a scalar value.
                This is an NDArray of the same size as center.
        """
        # store basic attributes
        self.element_shape = permittivity.shape[-1:] if type == "diagonal" else ()
        self.ndim = permittivity.ndim - len(self.element_shape)
        self.pixel_size = expand_input(pixel_size, self.ndim, dtype=float)
        self.flexible_widths = bool(flexible_widths)
        self.backend = backend
        self._center_radius_override = center_radius_override
        self._scaling_applied = False  # to be set by '_scale' method
        self.type = {"scalar": "scalar", "diagonal": "diagonal"}[type.lower()]  # ensure type is valid

        # extend all inputs to the number of dimensions
        self.boundary_widths = expand_input(boundary_widths, (self.ndim, 2), dtype=int)
        periodic = periodic if periodic is not None else np.all(self.boundary_widths == 0, axis=-1)
        self.periodic = expand_input(periodic, self.ndim, dtype=bool)
        self.boundary_widths[self.periodic,] = 0  # ensure periodic boundaries have zero width
        self.boundary_function = expand_input(boundary_function, self.ndim, dtype=object)

        # compute shape (including boundaries), block boundaries, and slices for the region of interest (the original array)
        # first compute domain boundaries from n_domains or vice versa.
        if n_domains is None and domain_boundaries is None:
            self.blocked = False  # single domain case
            self.n_domains = (1,) * self.ndim
        elif n_domains is None and domain_boundaries is not None:
            self.blocked = True
            self.n_domains = tuple(len(splits) + 1 for splits in domain_boundaries)
        elif n_domains is not None and domain_boundaries is None:
            self.blocked = True
            self.n_domains = tuple(n_domains)
        else:
            raise ValueError("Cannot specify both n_domains and domain_boundaries. Please specify only one.")

        # When copy_data is True (default), the permittivity is copied to a new array with padding for the boundaries.
        # Otherwise, the permittivity is already assumed to be in the correct shape including boundaries,
        # and it is used directly without copying. This is used for internal purposes when splitting the medium into blocks.
        if copy_data:
            # compute full shape including boundaries, possibly with flexible widths for efficient FFTs
            self.roi_shape = permittivity.shape[: self.ndim]
            unpadded_shape = self.roi_shape + self.boundary_widths.sum(axis=-1)
            if domain_boundaries is not None:
                self.domain_boundaries = domain_boundaries
                self.full_shape = tuple(unpadded_shape)
            else:
                flexible = tuple(self.flexible_widths and not p for p in self.periodic)
                self.domain_boundaries, self.full_shape = _find_efficient_splitting_nd(
                    unpadded_shape, self.n_domains, flexible
                )
                # adjust boundaries to take into account padding
                padding = self.full_shape - unpadded_shape
                self.boundary_widths[:, 0] += padding // 2
                self.boundary_widths[:, 1] += padding - padding // 2

            # allocate new array and initialize with nan to catch any uninitialized values (should not happen)
            # todo: allow different backends for different blocks
            self.permittivity = backend.allocate(np.nan, self.full_shape + self.element_shape, is_complex=True)
            if self.blocked:
                self.permittivity = BlockArray(
                    self.permittivity, boundaries=self.domain_boundaries + ((),) * len(self.element_shape)
                )
        elif isinstance(permittivity, Array):
            # don't copy or pad the data, it is already in the correct shape including boundaries.
            if self.blocked:
                raise ValueError("Blocked media must be initialized with copy_data=True.")
            self.permittivity = permittivity
            self.full_shape = permittivity.shape[: self.ndim]
            self.roi_shape = tuple(self.full_shape - np.sum(self.boundary_widths, axis=-1))
            self.domain_boundaries = ((),) * self.ndim  # no domain boundaries
        else:
            raise ValueError("Invalid type for 'permittivity', should be Array if copy_data is False.")

        self.roi_slices = tuple(slice(bl, s - br) for s, (bl, br) in zip(self.full_shape, self.boundary_widths))
        self.roi_slices += (slice(None),) * len(self.element_shape)
        if copy_data:
            copy(self.permittivity[self.roi_slices], permittivity)

        if boundary_strength is not None:
            self.boundary_strength = expand_input(boundary_strength, self.element_shape, dtype=float)
        else:  # compute boundary_strenth using relative value. todo: remove gather and implement on device!
            center = np.mean(self.permittivity[self.roi_slices].gather(), axis=tuple(range(self.ndim)))
            self.boundary_strength = abs(center) * expand_input(
                boundary_strength_relative, self.element_shape, dtype=float
            )

        if copy_data:
            self._apply_absorbing_boundaries()
        # Compute center and radius of the intensity distribution. Also compute abs(permittivity).max() for checking pixel size.
        # and permittivity.imag.min() for checking accretivity.
        center, radius, self.max_abs_permittivity, i_min = enclosing_circle(self.permittivity, self.element_shape)  # type: ignore # permittivity[] is an array
        if center_radius_override is not None:
            center, radius = center_radius_override

        # ensure center and radius are arrays, even for scalar permittivity
        center_radius_shape = self.n_domains + self.element_shape if self.blocked else self.element_shape
        self.center = np.asarray(center, np.complex128).reshape(center_radius_shape)
        self.radius = np.asarray(radius, np.float64).reshape(center_radius_shape)

        # Avoid division by zero for constant medium components
        self.radius[self.radius == 0] = 1.0

        if copy_data:
            self._validate_data(i_min)

    def _validate_data(self, i_min):
        """Validates the permittivity data for potential issues that may affect the simulation."""
        # todo: find relative thresholds, not just 1e-8
        if any(w[0] == 0 or w[1] == 0 for w, p in zip(self.boundary_widths, self.periodic) if not p):
            raise ValueError("Non-periodic boundaries must have a non-zero boundary width.")

        if any(s == 1 for s, p in zip(self.roi_shape, self.periodic) if not p):
            logger.warning("Simulation has a size of 1 in a non-periodic dimension. This is most likely an error.")

        if not np.all(np.isfinite(self.center)) or not np.all(np.isfinite(self.radius)):
            raise ValueError("Input data contains nan or infinity")

        if np.all(self.radius + self.center.imag < 1e-8):
            raise ValueError("""There is no absorption in the medium and there are no absorbing boundaries.
                The simulation will not converge (a solution may not even exist).""")
        if i_min < 0:
            raise ValueError(
                f"Permittivity cannot contain gain (i.e. negative imaginary part), but the minimum value is {i_min}"
            )
        if i_min < 1e-8 and np.all(self.boundary_strength < 1e-8):
            raise ValueError(
                f"The simulation has (almost) no absorption and the boundaries are periodic. A solution may not exist."
            )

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
            retval = retval[self.roi_slices[dim]]
        return retval

    def split(self, radius_offset: float = 0.0) -> NDArray[np.object_]:
        """Splits the medium into blocks according to the previously specified domain boundaries.

        All blocks are Medium objects with the same scale, but possibly different shifts.
        The effective radius is computed as max(radius) + radius_offset,
        where radius is the radius that is found for each block.

        Args:
            radius_offset: A value to add to the maximum radius.
        Returns:
            A ndarray of Medium objects corresponding to the domains defined by the domain boundaries.
        """
        if not self.blocked:
            raise ValueError(
                "Cannot split medium that is not blocked. Please specify n_domains > 1 or domain_boundaries when creating the medium."
            )
        if self._scaling_applied:
            raise ValueError("The medium was already split.")
        self._scaling_applied = True  # to prevent splitting multiple times

        # take the maximum over all blocks, don't average over element dimensions (if any).
        radius = self.radius.max(axis=tuple(range(len(self.n_domains)))) + radius_offset  # type: ignore # type checker does not understand that self._radius is an array in the blocked case

        media = np.empty(self.n_domains, dtype=object)
        for idx, block, center in block_enumerate(self.permittivity, self.center):
            # only apply outside boundaries
            boundary_widths = tuple(
                (left if idx[d] == 0 else 0, right if idx[d] == self.n_domains[d] - 1 else 0)
                for d, (left, right) in enumerate(self.boundary_widths)
            )
            if any(np.sum(boundary_widths, axis=-1) > block.shape):
                raise ValueError(
                    f"Block {idx} is too small for the specified boundary widths {boundary_widths}. "
                    f"Block shape: {block.shape}, full shape: {self.full_shape}, boundary widths: {self.boundary_widths}"
                )
            media[idx] = Medium(
                block,
                pixel_size=self.pixel_size,
                backend=self.backend,
                boundary_widths=boundary_widths,
                periodic=tuple(self.periodic[d] and self.n_domains[d] == 1 for d in range(self.ndim)),
                boundary_function=self.boundary_function,
                flexible_widths=False,  # blocks were already copied
                boundary_strength=self.boundary_strength,
                center_radius_override=(center, radius),
                copy_data=False,
            )
        return media

    def check_pixel_size(self, shortest_wavelength: float):
        """Checks that the pixel size is sufficiently small for the given wavelength.

        Raises a value error if the pixel size is >= wavelength/2, and logs a warning if the pixel size is >= wavelength/3.

        Args:
            shortest_wavelength: shortest wavelength in the simulation (i.e. the wavelength in the material with the lowest wave velocity)
        """
        max_pixel_size = max(self.pixel_size)
        if max_pixel_size >= shortest_wavelength / 2:
            raise ValueError(
                f"Nyquist criterion violated: the pixel size must be smaller than half of the wavelength in the medium with the highest permittivity."
                f"The current pixel size is {max_pixel_size} and the smallest posisble pixel size is  {shortest_wavelength/2}."
            )
        if max_pixel_size >= shortest_wavelength / 3:
            logger.warning(
                "Pixel size is recommended to be < wavelength/3 for better accuracy. Consider using a smaller pixel size for better results."
            )

    def _scale(
        self, base_scale: complex, for_vector_field: bool = False
    ) -> tuple[NDArray[np.float64] | float, NDArray[np.complex128] | complex, NDArray[np.complex128] | complex]:
        """Applies scaling, shift and absorbing boundaries to the stored permittivity.

        This function modifies the permittivity in-place to apply the shift and scale, and returns the scale and shift that were applied.
        It should be called exactly once during the initialization of the domain, after the absorbing boundaries have been applied.
        After scaling, the permittivity array holds the value 1-base_scale*(V-center)/radius.
        The values of pre_scale=1, post_scale=base_scale/radius, and shift=1-post_scale * center * pre_scale are returned.

        For matrix permittivities, center and radius are vectors with different values for each row/column of the permittivity matrix.
        In this case, the permittivity is computed as 1-diag(post_scale) @ (V-diag(center)) @ diag(pre_scale) with
        pre_scale=1/sqrt(radius), post_scale=base_scale/sqrt(radius), and shift=1-post_scale * center * pre_scale are returned.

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
            pre_scale: Scale factor/diagonal matrix to apply to the source when adding (set to 1 for scalar permittivities to avoid needless multiplications).
            post_scale: Scale factor/diagonal matrix to apply to the final result. Includes the base_scale factor.
            shift: The shift that was applied to the permittivity after scaling (1+post_scale @ V0 @ pre_scale). This is an array of size `self.element_shape`.
        """
        if self.blocked:
            raise ValueError("Scaling is not implemented for blocked media. First split the medium into blocks.")
        if self._scaling_applied:
            raise ValueError(
                "Scale has already been set. Most likely this medium was already assigned to a different Domain object."
            )
        self._scaling_applied = True

        # Apply shift and scale.  (1-V_scat)
        # scalar case
        if self.type == "scalar":
            pre_scale = 1.0
            post_scale = complex(base_scale / self.radius.item())
            shift = complex(post_scale * self.center + 1.0)
            self.permittivity.scale(-post_scale, offset=shift, out=self.permittivity)
        elif self.type == "diagonal":
            scale = base_scale / self.radius
            shift = scale * self.center + 1.0
            self.permittivity.scale(
                self.backend.allocate(-scale), offset=self.backend.allocate(shift), out=self.permittivity
            )
            pre_scale = np.sqrt(1 / self.radius)
            post_scale = base_scale * pre_scale
        else:
            raise RuntimeError(f"Unknown medium type {self.type}")

        # add leading singleton dimension for broadcasting over vector components
        if for_vector_field:
            self.permittivity = self.permittivity.roll_axis(0, ndim=self.permittivity.ndim + 1)

        return pre_scale, post_scale, shift

    def apply(self, x: Array, /, *, out: Array):
        """Applies the operator B=1-V."""
        self.permittivity.multiply(x, out=out)

    def _apply_absorbing_boundaries(self):
        """Applies the absorbing boundaries to the permittivity array."""
        margin = 1  # overlap of 1 pixel is needed for the boundary function to work correctly
        for idx, bs in np.ndenumerate(self.boundary_strength):
            p = self.permittivity[(slice(None),) * self.ndim + idx]  # select element
            for fn, w, roi_slice in zip(self.boundary_function, self.boundary_widths, self.roi_slices):
                if sum(w) > 0:
                    left = p[: roi_slice.start + margin]
                    right = p[roi_slice.stop - margin :]
                    fn(left, right, margin=margin, boundary_strength=bs, backend=self.backend)
                p = p.roll_axis()


def _find_efficient_splitting_nd(
    shape: Iterable[int], n_domains: tuple[int, ...], flexible: tuple[bool, ...]
) -> tuple[tuple[tuple[int, ...], ...], tuple[int, ...]]:
    """Splits `shape` in to `n_domains` as equally and efficiently as possible.

    Note: do not rely on this function to return the same result in different versions of WaveSim,
    as different (more efficient) splittings may be found in future versions. This function is only intended for internal use.

    Args:
        shape: The shape of the array to split.
        n_domains: The number of domains to split the array into.
        flexible: A tuple of booleans indicating whether the total size in each dimension can be increased in order to find an efficient FFT size.
    Returns:
        domain_boundaries: The boundaries of the domains in each dimension. Can be used in call to BlockArray to split the array into domains.
        padded_shape: The shape of the array after padding to an efficient FFT size.
    """
    splits = [_find_efficient_splitting(s, n, f) for s, n, f in zip(shape, n_domains, flexible)]
    padded_shape = tuple(sum(s) for s in splits)
    boundaries = tuple(tuple(np.cumsum(s)[:-1]) for s in splits)
    return boundaries, padded_shape


def _find_efficient_splitting(length: int, n_domains: int, flexible: bool) -> tuple[int, ...]:
    """Splits `length` in to `n_domains` as equally and efficiently as possible.

    Note: do not rely on this function to return the same result in different versions of WaveSim,
    as different (more efficient) splittings may be found in future versions. This function is only intended for internal use.

    Args:
        length: The length of the array to split.
        n_domains: The number of domains to split the array into.
        flexible: A boolean indicating whether the total size can be increased in order to find an efficient FFT size.
    Returns:
        domain sizes: The sizes of the domains, sorted in ascending order. Will always sum to `length` if flexible is True.
    """
    if n_domains == 1:
        # no splitting needed, but still pad to an efficient size if requested
        fast_len = int(next_fast_len(length))  # type: ignore # wrong type hint for next_fast_len
        if not flexible and fast_len != length:
            logger.warning(f"Size {length} is not efficient for FFT.")
            return (length,)
        else:
            return (fast_len,)

    # find a set of efficient sizes that are close to the desired size of each subdomain
    # the dict.fromkeys trick is used to remove duplicates while preserving order
    # this way, we can search for sizes that are slightly larger or smaller than the desired size first
    approximate = round(length / n_domains)
    search_range = (0, 1, -1, 2, -2, 3, -3, 4, -4)
    possible_sizes = list(dict.fromkeys(int(next_fast_len(np.maximum(approximate + p, 1))) for p in search_range))  # type: ignore # wrong type hint for next_fast_len

    # loop over all combinations of sizes for the subdomains, and find the one that fits exactly or is closest to the desired length
    best_remainder = length
    best_combination = None
    for combi in itertools.combinations_with_replacement(possible_sizes, n_domains):
        remainder = length - sum(combi)
        if remainder == 0:
            return tuple(sorted(combi))  # exact fit, no padding needed

        if remainder < best_remainder and flexible:
            best_remainder = remainder
            best_combination = combi

    # no exact fit found, pad a bit
    if best_remainder < 0:
        return tuple(sorted(best_combination))  # type: ignore # best_combination is not None here

    # split into as many len1 as possible, and one smaller domain to make up the total length
    logger.warning(f"Size {length} is not efficient for FFT.")
    len1 = int(next_fast_len(approximate))  # type: ignore # wrong type hint for next_fast_len
    return (length % len1,) + (length // len1) * (len1,)


def enclosing_circle(
    x: Array, element_shape: tuple[int, ...]
) -> tuple[NDArray[np.complex128], NDArray[np.float64], float, float]:
    """Computes a circle enclosing all complex values in the array

    The circle does not need to be the smallest enclosing circle.
    It just should be large enough to contain all values:

    max ``|x-c|`` ≤ r

    The returned center and radius are arrays with shape:
    `*n_domains + element_dims,
    where n_domains is the number of domains in the blocked case,
    and element_dims is the number of extra dimensions for diagonal permittivity tensors (0 for scalar media, 1 for diagonal media).
    The _scale function converts this data to the correct shape for broadcasting with the permittivity.

    Returns:
        NDArray[np.complex128]: the center of the circle.
        NDArray[np.float64]: the radius of the circle
        float: the maximum absolute value of all elements in the array
        float: the minimum imaginary part of all elements in the array
    """
    if isinstance(x, BlockArray):
        c = np.empty(x.blocks.shape + element_shape, dtype=np.complex128)
        r = np.empty(x.blocks.shape + element_shape, dtype=np.float64)
        m = np.empty(x.blocks.shape + element_shape, dtype=np.float64)
        i_min = np.empty(x.blocks.shape + element_shape, dtype=np.float64)
        for idx, block in np.ndenumerate(x.blocks):
            c[idx], r[idx], m[idx], i_min[idx] = enclosing_circle(block, element_shape)  # type: ignore
        return c, r, m.max(), i_min.min()

    elif len(element_shape) == 1:
        # for diagonal permittivity matrices, we need to compute the enclosing circle for each element separately
        c = np.empty(element_shape, dtype=np.complex128)
        r = np.empty(element_shape, dtype=np.float64)
        m = np.empty(element_shape, dtype=np.float64)
        i_min = np.empty(element_shape, dtype=np.float64)
        for idx in range(element_shape[0]):
            select = (slice(None),) * (x.ndim - len(element_shape)) + (idx,)
            c[idx], r[idx], m[idx], i_min[idx] = enclosing_circle(x[select], element_shape=())
        return c, r, m.max(), i_min.min()

    elif isinstance(x, NumpyArray) or isinstance(x, CupyArray):
        # todo: convert to actual smallest circle
        # todo: avoid temporary memory allocations
        r_min = x.d.real.min()
        r_max = x.d.real.max()
        i_min = x.d.imag.min()
        i_max = x.d.imag.max()

        c = (r_min + r_max) / 2 + 1j * (i_min + i_max) / 2
        r = abs(x.d - c).max()  # todo: avoidable memory allocation here
        m = abs(x.d).max()  # todo: avoidable memory allocation here # type: ignore
        if isinstance(x, CupyArray):
            return c.get(), r.get(), m.item(), i_min.item()
        else:
            return np.array(c), np.array(r), m, i_min

    else:
        raise NotImplementedError(f"enclosing_circle not implemented for {x.__class__}")


@overload
def expand_input(value, shape: tuple[int, ...], *, dtype=None) -> np.ndarray: ...


@overload
def expand_input(value, shape: int, *, dtype=None) -> tuple: ...


def expand_input(value, shape: tuple[int, ...] | int, *, dtype=None) -> np.ndarray | tuple:
    """Helper function to expand an input argument to the given shape and dtype, using broadcasting rules.

    scalar input: all values the same
    1D input: distribute over first dimension, broadcast over second dimension
    2D input: copy
    3D input: not supported

    Args:
        value: The input value to expand. Can be a scalar, 1D array, or 2D array.
        shape: The desired shape of the output array. Can be a single integer or a tuple of 1 or two integers.
        dtype: The desired data type of the output array. If None, the data type of the input value is used.

    Returns:
        np.ndarray | tuple: The expanded data as a numpy array (when shape is a tuple) or a tuple (when shape is an integer).

    """
    value = np.asarray(value, dtype=dtype)
    if value.ndim == 0:
        # the input is a scalar, just expand to the desired size
        retval = np.full(shape, value, dtype=dtype)
    elif value.ndim == 1 and isinstance(shape, tuple) and len(shape) == 2:
        # the input is an 1-d array, but we need 2d. Automatically add a _trailing_ dimension
        retval = np.broadcast_to(value[:, np.newaxis], shape)
    else:
        if value.shape != shape and value.shape != (shape,):
            raise ValueError(f"Input shape {value.shape} does not match the required shape {shape}")
        retval = value

    if isinstance(shape, int):
        # convert to tuple if needed
        # also convert from numpy type to python type for better readability
        if dtype in (int, float, complex, bool):
            return tuple(dtype(r) for r in retval)
        else:
            return tuple(retval)
    else:
        return retval
