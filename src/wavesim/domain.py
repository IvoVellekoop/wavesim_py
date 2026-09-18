from abc import ABCMeta, abstractmethod

import numpy as np
from numpy.typing import NDArray
from wavesim.engine import Array, scalar, shape_like, Medium, expand_input, copy


class Domain(metaclass=ABCMeta):
    """Base class for all simulation domains

    This base class defines the interface for operations that are common for all simulation types,
    and for single or multi domain simulations.

    Domain provides an interface for algorithms to use, without knowing anything about the type of simulation
    (e.g. Helmholtz, Maxwell or Acoustic), the domain size, decomposition, floating point accuracy, etc.

    Attributes:
        pre_scale: Operator A is given by post⁻¹ (L+V) pre⁻¹. This is the `pre` part of the scaling.
            It is always real, and set to 1.0 for scalar problems.
        post_scale: Operator A is given by post⁻¹ (L+V) pre⁻¹. This is the `post` part of the scaling
            `post_scale` includes the phase term of the scale, so it is complex in general
        source_scale: Identical to pre_scale, except when the souce in the equation is defined with a minus
            sign (as in Helmholtz). Then it is equal to -pre_scale
        roi_slices: Slices to crop the result to the region if interest. For vector-fields, the first entry is slice(None),
            to select all elements of the vector field.
        shift: The shift V0
        roi_slices Slices to select the region of interest from the simulation data. Note:
            - for the medium, the vector or tensor dimensions (if any) are added to the _end_
            - for the solution (the field), the extra dimensions are added to the _start_
    """

    pre_scale: Array | float
    post_scale: Array | complex
    source_scale: Array | float
    shift: Array | complex

    def __init__(
        self,
        *,
        medium: Medium,
        vector_shape: shape_like,
    ):
        self._medium = medium
        self.vector_shape = tuple(vector_shape)
        self.ndim = medium.ndim

        # copy some properties from the medium for easy access
        # note that the roi_slices are different in 'medium', because there the last dimension(s) indicate the dimension of the permittivity
        # data of each voxel (scalar refractive index, diagonal density/compressibility, etc.).
        # and in domain.roi_slices, the first dimension(s) indicate the dimension of the vector field.
        self.element_ndim = len(self.vector_shape) - self.ndim
        self.backend = medium.backend
        self.roi_slices = (slice(None),) * self.element_ndim + medium.roi_slices[: self.ndim]
        self.full_shape = medium.full_shape
        self.pixel_size = medium.pixel_size
        self.periodic = medium.periodic
        self.buffers = {}
        self.fft_axes = tuple(range(self.element_ndim, self.element_ndim + self.ndim))
        # scale and shift are set by the subclasses, since they depend on the type of simulation (Helmholtz, Maxwell, Acoustic, etc.)

    def allocate(self, data: np.ndarray | scalar | None, is_complex=True, **kwargs) -> Array:
        """Allocates a new vector for the simulation."""
        return self._medium.backend.allocate(data, shape=self.vector_shape, is_complex=is_complex, **kwargs)

    def allocate_buffers(
        self,
        name: str,
        widths: int | tuple[int, ...] | tuple[tuple[int, ...], ...] | NDArray[np.integer],
        is_complex=True,
    ) -> NDArray[np.object_]:
        """Allocate buffers for the edges of the domains

        The buffers will be stored in a 3x3x... array, where the coordinates -1 and 1 correspond to the left and right edges of the domains, respectively.
        To access the buffers, use self.buffers[name].

        Args:
            name: The name of the buffers to allocate. This is used to identify the buffers when applying the domain decomposition corrections.
            widths: The widths of the buffer regions for each dimension, specified as a single integer (all buffers have the same width),
                as an 1-D tuple (different width along each dimension), or a 2-D tuple or array (different width for each edge)
            is_complex: Whether to allocate complex buffers. Default is True.

        Returns:
            the 3x3x... array of buffers.
        """
        widths = expand_input(widths, (self.ndim, 2), dtype=int)
        buffers = np.empty((3,) * self.ndim, dtype=object)
        for d in range(self.ndim):
            for side in [-1, 1]:
                w = widths[d][int(side == 1)]
                if w == 0:
                    continue
                buffer_shape = self.full_shape[:d] + (w,) + self.full_shape[d + 1 :]
                idx = (0,) * d + (side,) + (0,) * (self.ndim - d - 1)
                buffers[idx] = self.backend.allocate(data=None, shape=buffer_shape, is_complex=is_complex)
        self.buffers[name] = buffers
        return buffers

    @abstractmethod
    def medium(self, x: Array, /, *, out: Array):
        """Applies the operator B=1-V.

        Args:
            x: The input array
            out: The output array
        """
        ...

    def _kernel(self, x: Array, /, *, out: Array):
        """Applies the operator (L+1)^-1 in Fourier space"""
        raise NotImplementedError("This method should be implemented by subclasses")

    def _inverse_kernel(self, x: Array, /, *, out: Array):
        """Applies the operator (L+1) in Fourier space"""
        raise NotImplementedError("This method should be implemented by subclasses")

    def propagator(self, x: Array, /, *, out: Array):
        """Applies the operator (L+1)^-1 x."""
        if not x.is_full:
            copy(out, x)
            x = out

        x.fft(axes=self.fft_axes, out=out)
        self._kernel(out, out=out)
        out.ifft("forward", axes=self.fft_axes, out=out)

    def inverse_propagator(self, x: Array, /, *, out: Array):
        """Applies the operator (L+1) x .

        This operation is not needed for the Wavesim algorithm, but is provided for testing purposes,
        and can be used to evaluate the residue of the solution.
        """
        if not x.is_full:
            copy(out, x)  # todo: not tested
            x = out

        x.fft(axes=self.fft_axes, out=out)
        self._inverse_kernel(out, out=out)
        out.ifft("forward", axes=self.fft_axes, out=out)

    def coordinates_f(self, dim):
        """Returns the Fourier-space coordinates along the specified dimension"""
        # todo: make part of Array (include pixel size property)
        return self._medium.coordinates_f(dim)

    def stagger_shift_f(self, dim):
        """Returns the Fourier-domain half-grid shift operator S_d = exp(i * k_d * dx/2).

        Used by the staggered grid formulation to shift velocity components
        by half a pixel relative to the pressure grid.
        """
        k_d = self.coordinates_f(dim)
        return np.exp(0.5j * self.pixel_size[dim] * k_d)

    def coordinates(self, dim, coordinate_type: str = "linear", crop: bool = False):
        """Returns the real-space coordinates along the specified dimension, starting at 0"""
        return self._medium.coordinates(dim, coordinate_type=coordinate_type, crop=crop)
