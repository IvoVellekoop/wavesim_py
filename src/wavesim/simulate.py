import numpy as np
from typing import Callable, Optional, Sequence

from wavesim.engine.blockarray import split_equally
from wavesim.engine.cupyarray import CupyBackend
from wavesim.engine.functions import BoundarySpecs, pad_linear_absorption
from wavesim.engine.medium import Medium
from wavesim.engine.numpyarray import NumpyBackend

from .engine import BlockArray, SparseArray, Array
from .utilities import add_absorbing_boundaries
from .helmholtzdomain import Helmholtz
from .maxwelldomain import Maxwell
from .iteration import preconditioned_richardson


def simulate(
    permittivity: np.ndarray | Array,
    sources: Sequence[tuple[np.ndarray, Sequence[int]]],
    wavelength: float,
    pixel_size: float,
    boundary_width: float = 1.0,
    periodic: tuple[bool, ...] | bool = False,
    use_gpu: bool = True,
    n_domains: tuple[int, ...] | None = None,
    max_iterations: int = 100000,
    threshold: float = 1.0e-6,
    alpha: float = 0.75,
    full_residuals: bool = False,
    crop_boundaries: bool = True,
    callback: Optional[Callable] = None,
    **kwargs,
):
    """Simulate the Helmholtz equation or time-harmonic Maxwell's equations for non-magnetic and non-birefringent materials in 3D
    with a given permittivity grid and source(s). This is an advanced version of the simulate function for defining custom sources.
    Args:
        permittivity: np.ndarray, the permittivity grid. Must be a 3D array of complex numbers.
        sources: list of sources. Each source is a tuple of (array of complex numbers containing source values, position).
            array of complex numbers: the source data. Must be a 3D array of complex numbers, and smaller than or equal to permittivity.shape.
            position: a tuple of 3 or 4 integers, the position of the source in pixels.
                3 integers for solving the Helmholtz equation (scalar).
                4 integers (polarization axis, x, y, z) for solving time-harmonic Maxwell's equations for non-magnetic and non-birefringent materials (vector).
        wavelength: float, wavelength in micrometer (μm).
        pixel_size: float, pixel size in micrometer (μm) (the same for x, y, and z dimensions). Pixel size must be < wavelength/2, but we recommend using a pixel size of wavelength/4.
        boundary_width: float, boundary width in micrometer (μm). Default is 1.0 μm.
        periodic: tuple[bool, bool, bool], periodicity in each direction. Default is (False, False, False).
            This means that the simulation domain is not periodic in any direction and a wrapping correction is performed in each direction.
            If True in a direction, the simulation domain is periodic in that direction and no wrapping correction is performed.
        use_gpu: bool, if True, use CupyArray for GPU acceleration, else NumpyArray. Default is True.
        n_domains: tuple[int, int, int], number of domains in each direction (None for single domain). Default is None.
        max_iterations: int, maximum number of iterations. Default is 100000.
        threshold: float, tolerance for convergence. Default is 1.0e-6.
        alpha: float, relaxation factor for the preconditioned Richardson method. Default is 0.75.
        full_residuals: bool, if True, return full residuals, and if False, return only the final residual norm. Default is False.
        crop_boundaries: bool, if True, crop the boundaries of the field to remove the absorbing boundaries. Default is True.
        callback: Optional[Callable], callback function that is called after each iteration.
    Returns:
        u: np.ndarray, the field in the simulation domain
        iterations: int, number of iterations taken to converge
        residual_norm: float, norm of the residual at convergence
    """

    # Validate input
    if not isinstance(permittivity, np.ndarray) and not isinstance(permittivity, Array):
        raise TypeError("permittivity must be a numpy array or WaveSim Array")
    if pixel_size >= wavelength / 2:
        raise ValueError("Pixel size must be < wavelength/2")

    backend = CupyBackend(np.float32) if use_gpu else NumpyBackend(np.float32)
    boundary_width_integer = (np.asarray(boundary_width) / pixel_size).astype(int)  # Boundary width in pixels
    boundaries = BoundarySpecs(
        boundary_width_integer, padding_function=pad_linear_absorption, periodic=periodic, strength=1.0
    )
    medium = Medium(permittivity, boundaries=boundaries, pixel_size=pixel_size, backend=backend)
    roi = medium.roi_slices  # region of interest (with absorbing boundaries)

    # Create a SparseArray for the sources
    top_left = [s.start for s in roi]
    shape = medium.shape

    # Check if problem is scalar or vector (3 or 4 elements in source position tuple, respectively)
    if any(
        len(s[1]) == 4 for s in sources
    ):  # sources[i][0] is the source data and sources[i][1] is the source position
        vectorial = True  # Solve time-harmonic Maxwell's equations for non-magnetic and non-birefringent materials
        # Add polarization dimension to the following variables
        top_left = [0] + top_left
        shape = (3,) + shape
    else:
        vectorial = False  # Solve the Helmholtz equation
    data = [backend.allocate(s[0]) for s in sources]
    positions = [np.asarray(s[1]) + np.asarray(top_left) for s in sources]
    source = SparseArray(data, at=positions, shape=shape)

    # if n_domains is not None:
    #     permittivity_array = BlockArray(
    #         permittivity_array, boundaries=split_equally(permittivity_array.shape, n_domains)
    #     )

    if vectorial:
        domain = Maxwell(permittivity=medium, wavelength=wavelength)
        roi = (slice(None),) + medium.roi_slices  # add leading singleton dimension for polarization
    else:
        domain = Helmholtz(
            permittivity=permittivity_array,
            pixel_size=pixel_size,
            wavelength=wavelength,
            periodic=periodic,
            backend=backend,
        )

    u, iterations, residual_norm = preconditioned_richardson(
        domain,
        source,
        alpha=alpha,
        max_iterations=max_iterations,
        threshold=threshold,
        full_residuals=full_residuals,
        callback=callback,
        **kwargs,
    )
    # crop the field
    if crop_boundaries:
        u = u[*roi].squeeze()

    return u, iterations, residual_norm
