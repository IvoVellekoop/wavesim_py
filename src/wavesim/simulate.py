import numpy as np
from typing import Callable, Optional, Sequence, cast

from wavesim.engine import CupyBackend, NumpyBackend, Medium, Array, SparseArray, Medium, SparseArray, float_shape_like
from wavesim.helmholtzdomain import Helmholtz, Domain
from wavesim.helmholtzsplit import HelmholtzSplit
from wavesim.maxwelldomain import Maxwell
from wavesim.iteration import preconditioned_richardson


def simulate(
    permittivity: np.ndarray | Array,
    sources: Sequence[tuple[np.ndarray, float_shape_like]],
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
    display: bool = False,
    display_component: int = 0,
    display_cross_section: float = 0.5,
    display_update_interval: int = 500,
    display_show_convergence: bool = True,
    pseudo_propagation_distance: float | None = None,
    **kwargs,
):
    """Simulate the Helmholtz equation or time-harmonic Maxwell's equations for non-magnetic and non-birefringent materials in 3D with a given permittivity grid and source(s).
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
        n_domains: tuple[int, int, int], number of domains in each direction (None for single domain) for Helmholtz simulations. Not implemented for Maxwell's equations. Default is None.
        max_iterations: int, maximum number of iterations. Default is 100000.
        threshold: float, tolerance for convergence. Default is 1.0e-6.
        alpha: float, relaxation factor for the preconditioned Richardson method. Default is 0.75.
        full_residuals: bool, if True, return full residuals, and if False, return only the final residual norm. Default is False.
        crop_boundaries: bool, if True, crop the boundaries of the field to remove the absorbing boundaries. Default is True.
        callback: Optional[Callable], callback function that is called after each iteration. If provided,
            overrides the built-in display callback.
        display: bool, if True, show a live matplotlib display of the field and
            convergence during the simulation. Ignored if callback is provided.
            Default is False.
        display_component: int, which field component to display (0=Ex, 1=Ey,
            2=Ez). Ignored for Helmholtz (scalar). Default is 0 (Ex).
        display_cross_section: float, fractional position (0-1) along the first
            spatial axis at which to take a cross-section for 3-D fields.
            Default is 0.5 (mid-plane).
        display_update_interval: int, redraw every N iterations. Default 500.
        display_show_convergence: bool, if True, show the residual convergence
            plot above the field panel. Default is True.
        pseudo_propagation_distance: float, pseudo-propagation distance in wavelengths. Default is None.
            If provided, the number of iterations is automatically set to achieve this pseudo-propagation distance.
    Returns:
        u: np.ndarray, the field in the simulation domain
        iterations: int, number of iterations taken to converge
        residual_norm: float, norm of the residual at convergence
    """
    if not isinstance(permittivity, np.ndarray) and not isinstance(permittivity, Array):
        raise TypeError("permittivity must be a numpy array or WaveSim Array")

    # use vectorial mode (Maxwell) if any source has 4 position elements (polarization axis, x, y, z)
    vectorial = any(len(s[1]) == 4 for s in sources)
    boundary_width_integer = (np.asarray(boundary_width) / pixel_size).astype(int)
    backend = CupyBackend(np.float32) if use_gpu else NumpyBackend(np.float32)
    medium = Medium(
        permittivity,
        boundary_widths=boundary_width_integer,
        periodic=periodic,
        pixel_size=pixel_size,
        backend=backend,
        n_domains=n_domains,
    )

    # Create a SparseArray for the sources

    if vectorial:
        if n_domains is not None:
            raise NotImplementedError("Domain splitting not implemented for Maxwell's equations.")
        domain = Maxwell(permittivity=medium, wavelength=wavelength)
    elif n_domains is not None:
        domain = HelmholtzSplit(permittivity=medium, wavelength=wavelength)
    else:
        domain = Helmholtz(permittivity=medium, wavelength=wavelength)
    source = source_list_to_sparse_array(sources, domain)

    if pseudo_propagation_distance is not None:
        # Compute the pseudo-propagation distance per iteration in wavelengths [Osnabrugge et al., 2016; Mache and Vellekoop, 2026]
        shift = np.max(domain.all_shifts) if isinstance(domain, HelmholtzSplit) else domain.shift
        k0 = np.sqrt((shift - 1) / cast(complex, domain.post_scale)).real  # background wavenumber
        c = domain.post_scale  # scaling factor
        ppd_per_iter = np.abs(2 * k0 * c)  # pseudo-propagation distance in wavelengths per iteration
        max_iterations = int(np.ceil(pseudo_propagation_distance / ppd_per_iter))

    if display and callback is None:
        from .utilities.callbacks import DisplayCallback

        callback = DisplayCallback(
            component=display_component,
            cross_section=display_cross_section,
            update_interval=display_update_interval,
            pixel_size=pixel_size,
            show_convergence=display_show_convergence,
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

    if crop_boundaries:
        u = u[*domain.roi_slices].squeeze()

    return u, iterations, residual_norm


def source_list_to_sparse_array(sources: Sequence[tuple[np.ndarray, float_shape_like]], domain: Domain) -> SparseArray:
    """Converts a list of sources as returned by gaussian_beam, etc to a SparseArray

    This function is used to support the convertion in `simulate`.
    todo: rewrite all source functions to return SparseArrays, so that this function is no longer needed
    """
    total_ndim = len(domain.vector_shape)

    def _expand_pos(pos: tuple[int, ...]) -> np.ndarray:
        """Prepend zeros to the position vector (so that default position of source is in element 0)"""
        expanded_pos = np.zeros(total_ndim, dtype=int)
        expanded_pos[-len(pos) :] = pos
        return expanded_pos

    def _allocate_data(d: np.ndarray) -> Array:
        """Prepend singleton dimensions to the source data"""
        full_shape = (1,) * (total_ndim - d.ndim) + d.shape
        return domain.backend.allocate(d.reshape(full_shape))

    top_left = [s.start if s.start is not None else 0 for s in domain.roi_slices]
    data = [_allocate_data(s[0]) for s in sources]
    positions = [_expand_pos(s[1]) + top_left for s in sources]
    return SparseArray(data, at=positions, shape=domain.vector_shape)
