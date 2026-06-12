from typing import Iterable
import numpy as np

from wavesim.engine.array import Array, Backend
from wavesim.engine.functions import BoundarySpecs, pad, pad_interpolate
from wavesim.engine.numpyarray import NumpyArray


class Medium:
    def __init__(
        self,
        permittivity: Array | np.ndarray,
        boundaries: BoundarySpecs,
        pixel_size: float | Iterable[float],
        backend: Backend,
        center_radius_override: tuple[complex, float] | None = None,
    ):
        # If the data is not an array, wrap it in a NumpyArray
        # it will be converted to the proper backend during padding
        if not isinstance(permittivity, Array):
            permittivity = NumpyArray(permittivity)

        self.boundaries = boundaries
        self.pixel_size = tuple(pixel_size) if isinstance(pixel_size, Iterable) else (pixel_size,) * permittivity.ndim
        self.shape, self.roi_slices = boundaries.compute_padded_widths(permittivity.shape)
        self.ndim = len(self.shape)
        self.permittivity = backend.allocate(None, self.shape, is_complex=True)
        self.backend = backend

        # pad (todo: without applying boundaries) and copy to the proper backend
        pad_boundaries = BoundarySpecs(
            widths=boundaries.widths,
            periodic=boundaries.periodic,
            padding_function=boundaries.padding_function[0],
            **boundaries.padding_arguments,
        )
        pad(permittivity, pad_boundaries, out=self.permittivity, backend=backend)
        self.scale = 0.0  # to be set by 'prepare' method
        self.shift = 0.0j  # to be set by 'prepare' method
        self.center_radius_override = center_radius_override

        # scaling and application of the absorbing boundaries is done in the '_scale' method

    def coordinates_f(self, dim):
        """Returns the Fourier-space coordinates along the specified dimension"""
        coord = 2 * np.pi * np.fft.fftfreq(self.shape[dim], self.pixel_size[dim])
        return np.expand_dims(coord, axis=tuple(i for i in range(self.ndim) if i != dim))

    def coordinates(self, dim, coordinate_type: str = "linear"):
        """Returns the real-space coordinates along the specified dimension, starting at 0"""
        x = self.pixel_size[dim] * np.arange(self.shape[dim])
        if coordinate_type == "periodic":  # todo: not tested
            x -= self.pixel_size[dim] * (self.shape[dim] // 2)
            x = np.fft.ifftshift(x)
        elif coordinate_type == "centered":  # todo: not tested
            x -= self.pixel_size[dim] * (self.shape[dim] // 2)
        elif coordinate_type == "linear":
            pass
        else:
            raise ValueError(f"Unknown type {coordinate_type}")

        # shift to the correct axis and return
        return np.expand_dims(x, axis=tuple(i for i in range(self.ndim) if i != dim))

    def _scale(self, base_scale: complex, pre_multiplier: float) -> tuple[complex, complex]:
        """Determines the optimum shift to reduce ||V|| and scale so that ||V|| = base_scale.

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
        """
        if self.scale != 0.0:
            raise ValueError("Scale has already been set. This method should only be called once.")

        if self.center_radius_override is None:
            center, radius = self.permittivity.enclosing_circle(enforce_gain_free=True)
        else:
            center, radius = self.center_radius_override  # todo: not tested
        self.scale = base_scale / radius
        self.shift = self.scale * center + 1.0

        # Apply shift and scale.
        self.permittivity.scale(-self.scale, offset=self.shift, out=self.permittivity)  # 1-V_scat

        # add leading singleton dimension for broadcasting over vector components
        self.permittivity = self.permittivity.roll_axis(0, ndim=self.permittivity.ndim + 1)

        # we skipped multiplying the permittivity by the pre_multiplier, so we need to divide the scale by it to compensate
        self.scale /= pre_multiplier
        return self.scale, self.shift

    def apply(self, x: Array, /, *, out: Array):
        """Applies the operator B=1-V."""
        self.permittivity.multiply(x, out=out)
