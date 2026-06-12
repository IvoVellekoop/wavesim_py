from abc import ABCMeta, abstractmethod
from typing import Iterable

import numpy as np

from wavesim.engine.array import Array, scalar
from wavesim.engine.index_utils import shape_like
from wavesim.engine.medium import Medium


class Domain(metaclass=ABCMeta):
    """Base class for all simulation domains

    This base class defines the interface for operations that are common for all simulation types,
    and for single or multi domain simulations.

    Domain provides an interface for algorithms to use, without knowing anything about the type of simulation
    (e.g. Helmholtz or Maxwell), the domain size, decomposition, floating point accuracy, etc.
    """

    def __init__(
        self,
        *,
        medium: Medium,
        vector_shape: shape_like,
    ):
        self._medium = medium
        self.vector_shape = tuple(vector_shape)

        # copy some properties from the medium for easy access
        self.backend = medium.backend
        self.roi_shape = medium.roi_shape
        self.full_shape = medium.full_shape
        self.ndim = len(self.roi_shape)
        self.pixel_size = medium.pixel_size
        self.periodic = medium.periodic
        self.scale = 0.0  # to be set in the constructor (copied from medium)
        self.shift = 0.0j

    def allocate(self, data: np.ndarray | scalar | None, is_complex=True, **kwargs) -> Array:
        """Allocates a new vector for the simulation."""
        return self._medium.backend.allocate(data, shape=self.vector_shape, is_complex=is_complex, **kwargs)

    @abstractmethod
    def medium(self, x: Array, /, *, out: Array):
        """Applies the operator B=1-V.

        Args:
            x: The input array
            out: The output array
        """
        ...

    @abstractmethod
    def propagator(self, x: Array, /, *, out: Array):
        """Applies the operator (L+1)^-1 x."""
        ...

    @abstractmethod
    def inverse_propagator(self, x: Array, /, *, out: Array):
        """Applies the operator (L+1) x .

        This operation is not needed for the Wavesim algorithm, but is provided for testing purposes,
        and can be used to evaluate the residue of the solution.
        """
        ...

    def coordinates_f(self, dim):
        """Returns the Fourier-space coordinates along the specified dimension"""
        # todo: make part of Array (include pixel size property)
        return self._medium.coordinates_f(dim)

    def coordinates(self, dim, coordinate_type: str = "linear", crop: bool = True):
        """Returns the real-space coordinates along the specified dimension, starting at 0"""
        return self._medium.coordinates(dim, coordinate_type=coordinate_type, crop=crop)
