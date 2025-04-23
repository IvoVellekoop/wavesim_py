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

if os.path.basename(os.getcwd()) == "examples":
    os.chdir("..")


def simulate(
        permittivity: np.ndarray,
        source_type_list: Sequence[str],
        source_position_list: Sequence[shape_like],
        source_shape_list: Sequence[shape_like],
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
        permittivity: np.ndarray, the permittivity grid. Must be a 3D array of complex numbers. 
        source_type_list: list of source types. Must be from 'point', 'plane_wave', or 'gaussian_beam'
        source_position_list: list of the positions of the sources. Must be same length as source_type_list
        source_shape_list: list of shapes of the sources. Must be same length as source_type_list. 
            Each shape is a tuple of 3 integers and must be smaller than or equal to permittivity.shape. 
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
    #check that source_type_list, source_position_list, and source_shape_list are the same length
    if len(source_type_list) != len(source_position_list):
        raise ValueError("source_type_list and source_position_list must be the same length")

    # No source_shape_list needed if source_type is 'point'
    for i in range(len(source_type_list)):
        if source_type_list[i] == 'point':
            source_shape_list[i] = (1, 1, 1)

    if len(source_type_list) != len(source_shape_list):
        raise ValueError("source_type_list and source_shape_list must be the same length")
    
    source_list = []
    for source_type, source_shape in zip(source_type_list, source_shape_list):
        source = construct_source(source_type, source_shape)
        source_list.append(source)
    
    return simulate_advanced(
        permittivity=permittivity,
        source_list=source_list,
        source_position_list=source_position_list,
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
        permittivity: np.ndarray,
        source_list: Sequence[np.ndarray],
        source_position_list: Sequence[shape_like],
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
        source_list: list of sources. Each source must be a 3D array of complex numbers.
        source_position_list: list of the positions of the sources. Must be same length as source_type_list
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
    if not isinstance(permittivity, np.ndarray):
        raise TypeError("permittivity must be a numpy array")

    # Check that source_list and source_position_list are the same length
    if len(source_list) != len(source_position_list):
        raise ValueError("source_list and source_position_list must be the same length")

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

    # Create a SparseArray for the first source
    source = SparseArray(factory(source_list[0], dtype=permittivity.dtype),  # data for the source
                         at=source_position_list[0] + boundary_widths[:, 0],  # adjust the position (top left corner) of the source by boundary widths
                         shape=permittivity.shape)  # shape of the simulation domain
    # Add the other sources (if any) to the first one
    for i in range(1, len(source_list)):
        source = SparseArray.__add__(source, 
                                     SparseArray(factory(source_list[i], dtype=permittivity.dtype), 
                                                 at=source_position_list[i] + boundary_widths[:, 0],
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
