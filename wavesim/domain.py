from abc import ABCMeta, abstractmethod
from typing import Optional

import numpy as np

from wavesim.numpyengine import Engine, Array, array_like, scalar


class Domain(metaclass=ABCMeta):
    """Base class for all simulation domains

    This base class defines the interface for operations that are common for all simulation types,
    and for single or multi domain simulations.

    Domain provides an interface for algorithms to use, without knowing anything about the type of simulation (e.g. Helmholtz or Maxwell),
    the domain size, decomposition, floating point accuracy, etc.
    """

    def __init__(self, pixel_size: float, shape: tuple[int, ...], engine: Engine):
        self.pixel_size = pixel_size
        self.scale = None
        self.shift = None
        self.shape = shape
        self._engine = engine

    def allocate(self, data: Optional[array_like] = None):
        return self._engine.allocate(self.shape, data)

    def sparse(self, data: tuple[tuple[tuple[int, ...], array_like], ...]) -> Array:
        """Creates a sparse array with the specified values at the specified locations
        Args:
            data: A tuple of (position, value) pairs, where each position is the starting coordinate of a non-zero block,
                and ``value `` is a scalar or np.ndarray holding the values of the block.
        """
        return self._engine.sparse(data, shape=self.shape)

    def inner_product(self, a: Array, b: Array) -> complex:
        """Computes the inner product of two data vectors

        Note:
            The vectors may be represented as multidimensional arrays,
            but these arrays must be contiguous for this operation to work.
            Although it would be possible to use flatten(), this would create a
            copy when the array is not contiguous, causing a hidden performance hit.
        """
        return self._engine.inner_product(a, b)

    @abstractmethod
    def medium(self, x: Array, *, out: Array):
        """Applies the operator 1-Vscat."""
        pass

    def mix(self, weight_a: complex, a: Array, weight_b: complex, b: Array, *, out: Array):
        """Mixes two data arrays and stores the result in the specified slot"""
        self._engine.mix(weight_a, a, weight_b, b, out=out)

    def add(self, a: Array, b: Array, *, out: Array):
        """Adds two data arrays and stores the result in the specified slot"""
        self._engine.add(a, b, out=out)

    def subtract(self, a: Array, b: Array, *, out: Array):
        """Subtracts two data arrays and stores the result in the specified slot"""
        self._engine.subtract(a, b, out=out)

    def multiply(self, a: Array, b: Array, *, out: Array):
        """Multiplies two data arrays and stores the result in the specified slot"""
        self._engine.multiply(a, b, out=out)

    def scalar_multiply(self, a: complex, b: Array, *, offset: scalar = 0.0, out: Array):
        """Multiplies a data array with a scalar and stores the result in the specified slot"""
        self._engine.scale(a, b, offset=offset, out=out)

    @abstractmethod
    def propagator(self, x: Array, *, out: Array):
        """Applies the operator (L+1)^-1 x."""
        ...

    @abstractmethod
    def inverse_propagator(self, x: Array, *, out: Array):
        """Applies the operator (L+1) x .

        This operation is not needed for the Wavesim algorithm, but is provided for testing purposes,
        and can be used to evaluate the residue of the solution.
        """
        ...

    def coordinates_f(self, dim):
        """Returns the Fourier-space coordinates along the specified dimension"""
        return (2 * np.pi * np.fft.fftfreq(self.shape[dim], self.pixel_size)).reshape(_shapes[dim])

    def coordinates(self, dim, coordinate_type: str = "linear"):
        """Returns the real-space coordinates along the specified dimension, starting at 0"""
        x = self.pixel_size * np.arange(self.shape[dim])
        if coordinate_type == "periodic":
            x -= self.pixel_size * (self.shape[dim] // 2)
            x = np.fft.ifftshift(x)  # todo: or fftshift?
        elif coordinate_type == "centered":
            x -= self.pixel_size * (self.shape[dim] // 2)
        elif coordinate_type == "linear":
            pass
        else:
            raise ValueError(f"Unknown type {coordinate_type}")

        return x.reshape(_shapes[dim])


_shapes = [[-1, 1, 1], [1, -1, 1], [1, 1, -1]]
