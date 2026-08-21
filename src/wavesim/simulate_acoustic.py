import numpy as np
from numpy.typing import NDArray
from typing import Callable, Optional, Sequence

from wavesim.engine import CupyArray, NumpyArray, SparseArray, Array, copy, Medium
from wavesim.acousticdomain import Acoustic, compute_acoustic_potential
from wavesim.engine.cupyarray import CupyBackend
from wavesim.engine.numpyarray import NumpyBackend
from wavesim.iteration import preconditioned_richardson
from wavesim.utilities.callbacks import DisplayCallback


def simulate_acoustic(
    rho: NDArray[np.floating] | NumpyArray,
    c: NDArray[np.floating] | NumpyArray,
    a: NDArray[np.floating] | NumpyArray,
    sources: Sequence[tuple[np.ndarray, Sequence[int]]],
    frequency: float,
    pixel_size: float,
    boundary_width: Optional[float] = None,
    periodic: tuple[bool, bool, bool] = (False, False, False),
    use_gpu: bool = True,
    max_iterations: int = 100000,
    threshold: float = 1.0e-6,
    alpha: float = 0.75,
    full_residuals: bool = False,
    crop_boundaries: bool = True,
    callback: Optional[Callable] = None,
    sponge: bool = True,
    staggered: bool = True,
    display: bool = False,
    display_component: int = 3,
    display_cross_section: float = 0.5,
    display_update_interval: int = 500,
    display_show_convergence: bool = True,
    **kwargs,
):
    """Simulate the time-harmonic acoustic wave equation for inhomogeneous media.

    This wrapper handles absorbing boundaries and source placement.

    Boundaries:
        The material arrays (rho, c, a) are edge-padded. A physical absorption
        sponge layer is then added to the boundary region by ramping up the
        absorption coefficient a (in Np/m) using a smooth cubic polynomial.
        This attenuates outgoing waves before they can wrap around the periodic
        FFT domain.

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
        boundary_width: Optional[int | Sequence[int]], absorbing boundary width in pixels.
            Default is None, which automatically sets it to 5 * max(wavelength).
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
        sponge: bool, if True, applies a physical absorption sponge layer to the
            boundaries. Default is True.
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

    factory = CupyArray if use_gpu else NumpyArray
    ndim = 3  # always 3-D grids

    # ------------------------------------------------------------------
    # 1. Compute boundary widths in pixels (per-dimension, per-side)
    # ------------------------------------------------------------------
    # todo: the convention is different from that in simulate!
    if boundary_width is None:
        c_max = float(np.max(c.gather() if hasattr(c, "gather") else c))
        lambda_max = c_max / frequency
        # Convert physical width to pixels
        bw = np.asarray(5.0 * lambda_max / pixel_size).astype(int)
    else:
        bw = np.asarray(boundary_width).astype(int)

    # # ------------------------------------------------------------------
    # # 2.5 Add a Physical Absorption Sponge Layer to the boundaries
    # # ------------------------------------------------------------------
    # if sponge:
    #     a_cpu = a_padded.gather()  # Extract numpy array (Nx, Ny, Nz) for scalar field
    #     for d in range(ndim):
    #         left_w = int(bw[d, 0])
    #         right_w = int(bw[d, 1])
    #         if left_w == 0 and right_w == 0:
    #             continue

    #         spatial_size = a_cpu.shape[d]
    #         full_filter = np.zeros(spatial_size, dtype=a_cpu.dtype)

    #         if left_w > 0:
    #             L_m = left_w * pixel_size
    #             max_alpha = 50.0 / L_m if L_m > 0 else 0.0
    #             x_l = np.linspace(1, 0, left_w)
    #             full_filter[:left_w] = max_alpha * (x_l**3)

    #         if right_w > 0:
    #             L_m = right_w * pixel_size
    #             max_alpha = 50.0 / L_m if L_m > 0 else 0.0
    #             x_r = np.linspace(0, 1, right_w)
    #             full_filter[-right_w:] = max_alpha * (x_r**3)

    #         shape = [1] * ndim
    #         shape[d] = spatial_size
    #         a_cpu += full_filter.reshape(shape)
    #    copy(a_cpu, out=a_padded)

    #     # ROI slices for later cropping
    #     roi = tuple(slice(bw[d, 0], -bw[d, 1] if bw[d, 1] > 0 else None) for d in range(ndim))
    # else:
    #     roi = tuple(slice(bw[d, 0], -bw[d, 1] if bw[d, 1] > 0 else None) for d in range(ndim))

    backend = CupyBackend(np.float32) if use_gpu else NumpyBackend(np.float32)
    medium = Medium(
        compute_acoustic_potential(c, rho, a, frequency),
        type="diagonal",
        boundary_widths=bw,
        periodic=periodic,
        pixel_size=pixel_size,
        backend=backend,
    )
    domain = Acoustic(
        medium=medium,
        frequency=frequency,
        staggered=staggered,
    )

    # Create a SparseArray for the sources
    roi = (slice(None),) + medium.roi_slices
    # component offset is 0. todo: this is inconsistent with rest, source is now in 0th component (=v_x) by default!
    top_left = [0] + [s.start for s in roi]
    shape = (4,) + medium.full_shape
    data = [backend.allocate(s[0]) for s in sources]
    positions = [np.asarray(s[1]) + np.asarray(top_left) for s in sources]
    source = SparseArray(data, at=positions, shape=shape)

    # todo: check scaling (should happen automattically!)
    # if comp in (0, 1, 2):
    #     # Velocity source: pre-scale to cancel domain.scale and apply Tl_v
    #     # Tl_v / (-domain.scale) = 1 / (1j * Tr_p) = -1j / Tr_p
    #     src_val = src_val * (-1j / domain.tr_p)
    # elif comp == 3:
    #     # Pressure source: pre-scale to cancel domain.scale and apply Tl_p
    #     # Tl_p / (-domain.scale) = 1 / (1j * Tr_v) = -1j / Tr_v
    #     src_val = src_val * (-1j / domain.tr_v)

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
    # 7. Recover physical field magnitudes (u_physical = Tr * x_solver)
    #    The solver returns the internal variable x. The physical field
    #    requires un-scaling by the per-component Tr factors which differ
    #    by orders of magnitude for velocity vs pressure.
    # ------------------------------------------------------------------
    # todo: should happen automatically
    # u[0:3] *= domain.tr_v
    # u[3] *= domain.tr_p

    # ------------------------------------------------------------------
    # 8. Crop boundaries and squeeze singleton dimensions
    # ------------------------------------------------------------------
    if crop_boundaries:
        full_roi = (slice(None),) + roi
        u = u[*full_roi]

    # Always remove singleton spatial dimensions (e.g. Ny=1, Nz=1 in 1D sims)
    u = u.squeeze()

    return u, iterations, residual_norm
