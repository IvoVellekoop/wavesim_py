import numpy as np
from numpy.typing import NDArray
from typing import Callable, Optional, Sequence

from wavesim.engine import CupyArray, NumpyArray, SparseArray, Array, copy, Medium
from wavesim.acousticdomain import Acoustic
from wavesim.engine.cupyarray import CupyBackend
from wavesim.engine.numpyarray import NumpyBackend
from wavesim.iteration import preconditioned_richardson
from wavesim.utilities.callbacks import DisplayCallback
from wavesim.simulate import source_list_to_sparse_array
from wavesim.utilities.utilities import add_pmllike_boundaries, add_pmllike_angle_boundaries


def simulate_acoustic(
    rho: NDArray[np.floating] | NumpyArray,
    c: NDArray[np.floating] | NumpyArray,
    a: NDArray[np.floating] | NumpyArray,
    sources: Sequence[tuple[np.ndarray, Sequence[int]]],
    frequency: float,
    pixel_size: float,
    boundary_width: Optional[float] = None,
    periodic: tuple[bool, bool, bool] = (False, False, False),
    absorbing_type: str = "pml-like",
    use_gpu: bool = True,
    max_iterations: int = 100000,
    threshold: float = 1.0e-6,
    alpha: float = 0.75,
    full_residuals: bool = False,
    crop_boundaries: bool = True,
    callback: Optional[Callable] = None,
    staggered: bool = True,
    display: bool = False,
    display_component: int = 3,
    display_cross_section: float = 0.5,
    display_update_interval: int = 500,
    display_show_convergence: bool = True,
    tuning_angle_deg: float = 45.0,
    pseudo_propagation_distance: float | None = None,
    **kwargs,
):
    """Simulate the time-harmonic acoustic wave equation for inhomogeneous media.

    This wrapper handles absorbing boundaries and source placement.

    Boundaries:
        The material arrays (rho, c, a) are edge-padded.
        If absorbing_type="pml-like" (default), an Impedance-Matched Isotropic Sponge is
        applied. This is strictly passive (no gain) and reflectionless at
        normal incidence.
        If absorbing_type="pml-like-angle", an Angle-Tuned Isotropic Sponge is
        applied. This perfectly absorbs waves at tuning_angle_deg instead of
        normal incidence, which can suppress grazing reflections.

    Args:
        rho: np.ndarray, density grid. Must be a 3D array.
        c: np.ndarray, speed of sound grid. Must be a 3D array, same shape as rho.
        a: np.ndarray, absorption coefficient grid. Must be a 3D array, same shape as rho.
        sources: list of sources. Each source is a tuple of
            (array of complex numbers containing source values, position).
            Position is a tuple of 4 integers: (component, x, y, z) where
            component in {0=vx, 1=vy, 2=vz, 3=p}.
        frequency: float, frequency.
        pixel_size: float, pixel size.
        boundary_width: Optional[float], absorbing boundary width in physical
            units (same units as pixel_size, e.g. metres).
            Default is None, which automatically sets it to 5 * max(wavelength).
        absorbing_type: str, "pml-like" or "pml-like-angle". Default "pml-like".
        staggered: bool, if True (default), use a staggered grid where
            velocity components are shifted by half a pixel relative to the
            pressure grid.  This preserves skew-Hermitian structure and
            improves accuracy for heterogeneous density.  If False, use
            the original collocated grid.
        periodic: tuple[bool, bool, bool], periodicity in each spatial direction.
            Default is (False, False, False).
        use_gpu: bool, if True use CupyArray for GPU acceleration.
            Default is True.
        max_iterations: int, maximum Richardson iterations. Default 100000.
        threshold: float, convergence tolerance. Default 1.0e-6.
        alpha: float, Richardson relaxation factor. Default 0.75.
        full_residuals: bool, if True return full residual history.
            Default is False.
        crop_boundaries: bool, if True crop absorbing boundaries from the
            returned field. Default is True.
        callback: Optional[Callable], called after each iteration. If provided,
            overrides the built-in display callback.
        display: bool, if True, show a live matplotlib display of the field and
            convergence during the simulation. Ignored if callback is provided.
            Default is False.
        display_component: int, which field component to display (0=vx, 1=vy,
            2=vz, 3=p). Default is 3 (pressure).
        display_cross_section: float, fractional position (0-1) along the first
            spatial axis at which to take a cross-section for 3-D fields.
            Default is 0.5 (mid-plane).
        display_update_interval: int, redraw every N iterations. Default 50.
        display_show_convergence: bool, if True, show the residual convergence
            plot above the field panel. Default is True.
        tuning_angle_deg: float, angle in degrees for pml-like-angle boundary. Default 45.0.
        pseudo_propagation_distance: float, pseudo-propagation distance in wavelengths of max(c). Default is None.
            If provided, the number of iterations is automatically set to achieve this pseudo-propagation distance.

    Returns:
        u: np.ndarray, the 4-component field (vx, vy, vz, p) in the
            simulation domain. Shape is (4, Nx, Ny, Nz) (or squeezed if
            crop_boundaries is True and singleton dimensions are present).
        iterations: int, number of iterations to convergence.
        residual_norm: float (or array), residual norm at convergence.
    """
    # ------------------------------------------------------------------
    # 0. Validate inputs
    # ------------------------------------------------------------------
    for name, arr in [("rho", rho), ("c", c), ("a", a)]:
        if not isinstance(arr, (np.ndarray, Array)):
            raise TypeError(f"{name} must be a numpy array or WaveSim Array")

    # ------------------------------------------------------------------
    # 1. Compute boundary widths in pixels (per-dimension, per-side)
    # ------------------------------------------------------------------
    if boundary_width is None:
        c_max = float(np.max(c.gather() if hasattr(c, "gather") else c))
        lambda_max = c_max / frequency
        boundary_width_physical = 5.0 * lambda_max
    else:
        boundary_width_physical = float(np.asarray(boundary_width))

    bw = int(np.round(boundary_width_physical / pixel_size))

    # ------------------------------------------------------------------
    # 2. Pad rho, c, a and add absorption layer to boundaries
    # ------------------------------------------------------------------
    if absorbing_type == "pml-like":
        (rho_x, rho_y, rho_z, kappa_p), roi = add_pmllike_boundaries(rho, c, a, frequency, bw, periodic, pixel_size)
        potential = np.stack([kappa_p, rho_x, rho_y, rho_z], axis=-1)
    elif absorbing_type == "pml-like-angle":
        (rho_x, rho_y, rho_z, kappa_p), roi = add_pmllike_angle_boundaries(
            rho, c, a, frequency, bw, periodic, pixel_size, tuning_angle_deg=tuning_angle_deg
        )
        potential = np.stack([kappa_p, rho_x, rho_y, rho_z], axis=-1)
    else:
        raise ValueError(f"absorbing_type must be 'pml-like' or 'pml-like-angle', got {absorbing_type!r}")

    # ------------------------------------------------------------------
    # 4. Build Medium from pre-processed potential.
    #    copy_data=False: Medium skips its own padding and boundary absorption
    #    (they were already applied above). Medium still computes geometry
    #    (roi_slices, enclosing_circle, center, radius, scaling).
    # ------------------------------------------------------------------
    backend = CupyBackend(np.float32) if use_gpu else NumpyBackend(np.float32)
    medium = Medium(
        backend.allocate(potential),  # already an Array — triggers copy_data=False path
        type="diagonal",
        boundary_widths=bw,  # tells Medium where the ROI is
        periodic=periodic,
        pixel_size=pixel_size,
        backend=backend,
        copy_data=False,  # skip re-padding and re-absorption
        flexible_widths=False,  # keep exact padded dimensions
    )
    domain = Acoustic(
        medium=medium,
        frequency=frequency,
        staggered=staggered,
    )

    # Create a SparseArray for the sources
    source = source_list_to_sparse_array(sources, domain)

    # ------------------------------------------------------------------
    # 5. Pseudo-propagation distance: sets max_iterations
    # ------------------------------------------------------------------
    if pseudo_propagation_distance is not None:
        # Compute the pseudo-propagation distance per iteration in wavelengths: speed of the iteration's wave front [Osnabrugge et al., 2016]
        shift = domain.shift.gather().ravel()
        beta, alpha_shift = complex(shift[0]), complex(shift[1])  # compressibility and density shifts
        b = domain._medium.permittivity.gather()[
            domain._medium.roi_slices
        ]  # B = 1 - V in the ROI: [B_kappa, B_rho, ...]
        a_p, a_v = beta - b[..., 0], alpha_shift - b[..., 1]  # diagonal of L+1-B: local scaled kappa and rho
        k_loc = np.sqrt(-a_v * a_p) / domain.k_scale  # local physical wavenumber
        v = 2 * alpha * domain.k_scale**2 * np.abs(k_loc) / np.abs(a_v + a_p)  # front speed, metres per iteration
        lambda_max = float(np.max(c.gather() if hasattr(c, "gather") else c)) / frequency  # reference wavelength
        ppd_per_iter = np.min(v) / lambda_max  # slowest material in the ROI: conservative
        max_iterations = int(np.ceil(pseudo_propagation_distance / ppd_per_iter))

    # ------------------------------------------------------------------
    # 6. Run the solver
    # ------------------------------------------------------------------
    if display and callback is None:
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

    # ------------------------------------------------------------------
    # 7. Crop boundaries and squeeze singleton dimensions
    # ------------------------------------------------------------------
    if crop_boundaries:
        u = u[*domain.roi_slices]

    # Always remove singleton spatial dimensions (e.g. Ny=1, Nz=1 in 1D sims)
    u = u.squeeze()

    return u, iterations, residual_norm
