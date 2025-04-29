import os
import sys

import numpy as np
from typing import Callable, Optional, Sequence

sys.path.append(".")
from wavesim.engine import BlockArray, CupyArray, NumpyArray, SparseArray
from wavesim.engine.index_utils import shape_like
from wavesim.helmholtzdomain import HelmholtzDomain
from wavesim.iteration import preconditioned_richardson
from wavesim.utilities import add_absorbing_boundaries, construct_source


def simulate(
        permittivity: np.ndarray | NumpyArray,
        sources: Sequence[tuple [str, shape_like, shape_like] ],
        wavelength: float,
        pixel_size: float,
        boundary_wavelengths: int = 4,
        periodic: tuple[bool, bool, bool] = (False, False, False),
        useGpu: bool = True,
        n_domains: tuple[int, int, int] = None,
        max_iterations: int = 10000,
        threshold: float = 1.0e-6,
        alpha: float = 0.75,
        full_residuals: bool = False,
):
    """ Simulate the Helmholtz equation in 3D with a given permittivity grid and source(s).
    This function is a wrapper around the simulate_advanced function and allows for multiple sources of different predefined types.
    Args:
        permittivity: np.ndarray or NumpyArray, the permittivity grid. Must be a 3D array of complex numbers. 
        sources: list of sources. Each source is a tuple of (type, position, shape).
            type: must be from 'point', 'plane_wave', or 'gaussian_beam'.
            position: a tuple of 3 integers, the position of the source in pixels.
            shape: a tuple of 3 integers, the shape of the source in pixels. Must be smaller than or equal to permittivity.shape.
                For 'point' sources, input None.
                For 'plane_wave' and 'gaussian_beam' sources, the dimensions should be > 1 in the 2 axes of the plane in which you wish to create the sources, and 1 in the remaining axis. E.g. for a source in the YZ plane, the shape should be (1, n_size[1], n_size[2]), where n_size is the size of the permittivity grid.
        wavelength: float, wavelength in um.
        pixel_size: float, pixel size in um (the same for x, y, and z dimensions). Pixel size must be < wavelength/2, but we recommend using a pixel size of wavelength/4.
        boundary_wavelengths: int, the boundary width in number of wavelengths. Default is 4.
        periodic: tuple[bool, bool, bool], periodicity in each direction. Default is (False, False, False).
            This means that the simulation domain is not periodic in any direction and a wrapping correction is performed in each direction.
            If True in a direction, the simulation domain is periodic in that direction and no wrapping correction is performed.
        useGpu: bool, if true use CupyArray for GPU acceleration, else NumpyArray. Default is True.
        n_domains: tuple[int, int, int], number of domains in each direction (None for single domain). Default is None.
        max_iterations: int, maximum number of iterations. Default is 10000.
        threshold: float, tolerance for convergence. Default is 1.0e-6.
        alpha: float, relaxation factor for the preconditioned Richardson method. Default is 0.75.
        full_residuals: bool, if true return full residuals, and if False, return only the final residual norm. Default is False.
    Returns:
        u: np.ndarray, the field in the simulation domain
        iterations: int, number of iterations taken to converge
        residual_norm: float, norm of the residual at convergence
    """
    advanced_sources = []
    for source_type, position, source_shape in sources:
        if source_type == 'point':
            source_shape = (1, 1, 1)
        source = construct_source(source_type, source_shape)
        advanced_sources.append((source, position))   
   
    return simulate_advanced(
        permittivity=permittivity,
        sources=advanced_sources,
        wavelength=wavelength,
        pixel_size=pixel_size,
        boundary_wavelengths=boundary_wavelengths,
        periodic=periodic,
        useGpu=useGpu,
        n_domains=n_domains,
        max_iterations=max_iterations,
        threshold=threshold,
        alpha=alpha,
        full_residuals=full_residuals,
    )


def simulate_advanced(        
        permittivity: np.ndarray | NumpyArray,
        sources: Sequence[tuple [np.ndarray, shape_like] ],
        wavelength: float,
        pixel_size: float,
        boundary_wavelengths: int = 4,
        periodic: tuple[bool, bool, bool] = (False, False, False),
        useGpu: bool = True,
        n_domains: tuple[int, int, int] = None,
        max_iterations: int = 10000,
        threshold: float = 1.0e-6,
        alpha: float = 0.75,
        full_residuals: bool = False,
        crop_boundaries: bool = True,
        callback: Optional[Callable] = None,
        **kwargs,
):
    """ Simulate the Helmholtz equation in 3D with a given permittivity grid and source(s). This is an advanced version of the simulate function for defining custom sources.
    Args:
        permittivity: np.ndarray, the permittivity grid. Must be a 3D array of complex numbers. 
        sources: list of sources. Each source is a tuple of (array of complex numbers containing source values, position).
            array of complex numbers: the source data. Must be a 3D array of complex numbers, and smaller than or equal to permittivity.shape.
            position: a tuple of 3 integers, the position of the source in pixels.
        wavelength: float, wavelength in um.
        pixel_size: float, pixel size in um (the same for x, y, and z dimensions). Pixel size must be < wavelength/2, but we recommend using a pixel size of wavelength/4.
        boundary_wavelengths: int, the boundary width in number of wavelengths. Default is 4.
        periodic: tuple[bool, bool, bool], periodicity in each direction. Default is (False, False, False).
            This means that the simulation domain is not periodic in any direction and a wrapping correction is performed in each direction.
            If True in a direction, the simulation domain is periodic in that direction and no wrapping correction is performed.
        useGpu: bool, if true use CupyArray for GPU acceleration, else NumpyArray. Default is True.
        n_domains: tuple[int, int, int], number of domains in each direction (None for single domain). Default is None.
        max_iterations: int, maximum number of iterations. Default is 10000.
        threshold: float, tolerance for convergence. Default is 1.0e-6.
        alpha: float, relaxation factor for the preconditioned Richardson method. Default is 0.75.
        full_residuals: bool, if true return full residuals, and if False, return only the final residual norm. Default is False.
        crop_boundaries: bool, if true crop the boundaries of the field to remove the absorbing boundaries. Default is True.
        callback: Optional[Callable], callback function that is called after each iteration.
    Returns:
        u: np.ndarray, the field in the simulation domain
        iterations: int, number of iterations taken to converge
        residual_norm: float, norm of the residual at convergence
    """
    # Give TypeError if permittivity is not a numpy array
    if not isinstance(permittivity, np.ndarray) and not isinstance(permittivity, NumpyArray):
        raise TypeError("permittivity must be a numpy array")

    factory = CupyArray if useGpu else NumpyArray # resolve to NumpyArray for CPU, CupyArray for GPU acceleration

    # Parameters
    if pixel_size >= wavelength / 2:
        raise ValueError("Pixel size must be < wavelength/2")
    boundary_width = int(boundary_wavelengths * wavelength / pixel_size)  # Boundary width in pixels
    boundary_widths = np.full((3, 2), boundary_width, dtype=np.int32)
    boundary_widths[np.array(periodic)] = 0

    # permittivity shape adjusted to include the absorbing boundaries
    permittivity = add_absorbing_boundaries(NumpyArray(permittivity), boundary_widths, strength=1.0)
    permittivity = factory(permittivity)

    #sources[i][0] is the source data and sources[i][1] is the source position
    # Create a SparseArray for the first source
    source = SparseArray(factory(sources[0][0], dtype=permittivity.dtype),  # data for the source
                         at=sources[0][1] + boundary_widths[:, 0],  # adjust the position (top left corner) of the source by boundary widths
                         shape=permittivity.shape)  # shape of the simulation domain
    # Add the other sources (if any) to the first one
    for i in range(1, len(sources)):
        source = SparseArray.__add__(source, 
                                     SparseArray(factory(sources[i][0], dtype=permittivity.dtype), 
                                                 at=sources[i][1] + boundary_widths[:, 0],
                                                 shape=permittivity.shape))

    if n_domains is not None:
        permittivity = BlockArray(permittivity, n_domains=n_domains, factories=factory)

    domain = HelmholtzDomain(permittivity=permittivity, 
                             pixel_size=pixel_size, 
                             wavelength=wavelength, 
                             periodic=periodic)

    u, iterations, residual_norm = preconditioned_richardson(domain, 
                                                             source, 
                                                             alpha=alpha, 
                                                             max_iterations=max_iterations, 
                                                             threshold=threshold, 
                                                             full_residuals=full_residuals,
                                                             callback=callback,
                                                             **kwargs)
    # crop the field
    if crop_boundaries:
        roi = (slice(boundary_widths[i][0], u.shape[i]-boundary_widths[i][1]) for i in range(3))
        u = u[*roi].squeeze()

    return u, iterations, residual_norm
