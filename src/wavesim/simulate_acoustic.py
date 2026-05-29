import numpy as np
from typing import Callable, Optional, Sequence

from .engine import CupyArray, NumpyArray, SparseArray, Array
from .engine.functions import pad
from .engine.array import as_complex
from .acousticdomain import Acoustic
from .iteration import preconditioned_richardson
from .utilities.callbacks import AcousticDisplayCallback

def simulate_acoustic(
    rho: np.ndarray | NumpyArray,
    c: np.ndarray | NumpyArray,
    a: np.ndarray | NumpyArray,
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

    # Nyquist limit: pixel size must be less than half the minimum wavelength
    c_min = float(np.min(c.gather() if hasattr(c, "gather") else c))
    if pixel_size >= c_min / (2.0 * frequency):
        raise ValueError(
            f"Nyquist criterion violated: Pixel size ({pixel_size}) must be < min(c)/(2*frequency) ({c_min / (2.0 * frequency)})"
        )

    factory = CupyArray if use_gpu else NumpyArray
    ndim = 3  # always 3-D grids

    # ------------------------------------------------------------------
    # 1. Compute boundary widths in pixels (per-dimension, per-side)
    # ------------------------------------------------------------------
    if boundary_width is None:
        c_max = float(np.max(c.gather() if hasattr(c, "gather") else c))
        lambda_max = c_max / frequency
        # Convert physical width to pixels
        boundary_width_pixels = np.asarray(5.0 * lambda_max / pixel_size).astype(int)
    else:
        boundary_width_pixels = np.asarray(boundary_width).astype(int)

    if np.isscalar(boundary_width_pixels) or boundary_width_pixels.ndim == 0:
        bw = np.full((ndim, 2), int(boundary_width_pixels))
    elif boundary_width_pixels.shape == (ndim,):
        bw = np.repeat(boundary_width_pixels[:, None], 2, axis=1)
    else:
        bw = np.asarray(boundary_width_pixels)
    # Zero out periodic dimensions
    bw[np.asarray(periodic), :] = 0

    # ------------------------------------------------------------------
    # 2. Pad rho, c, a (edge-replicate)
    # ------------------------------------------------------------------
    rho_padded = pad(factory(rho), bw, mode="edge", block_array=False)
    c_padded   = pad(factory(c),   bw, mode="edge", block_array=False)
    a_padded   = pad(factory(a),   bw, mode="edge", block_array=False)

    # ------------------------------------------------------------------
    # 2.5 Add a Physical Absorption Sponge Layer to the boundaries   
    # ------------------------------------------------------------------
    if sponge:
        a_cpu = a_padded.gather()  # Extract numpy array (Nx, Ny, Nz) for scalar field
        for d in range(ndim):
            left_w = int(bw[d, 0])
            right_w = int(bw[d, 1])
            if left_w == 0 and right_w == 0:
                continue
                
            spatial_size = a_cpu.shape[d]
            full_filter = np.zeros(spatial_size, dtype=a_cpu.dtype)
            
            if left_w > 0:
                L_m = left_w * pixel_size
                max_alpha = 50.0 / L_m if L_m > 0 else 0.0
                x_l = np.linspace(1, 0, left_w)
                full_filter[:left_w] = max_alpha * (x_l ** 3)
                
            if right_w > 0:
                L_m = right_w * pixel_size
                max_alpha = 50.0 / L_m if L_m > 0 else 0.0
                x_r = np.linspace(0, 1, right_w)
                full_filter[-right_w:] = max_alpha * (x_r ** 3)
                
            shape = [1] * ndim
            shape[d] = spatial_size
            a_cpu += full_filter.reshape(shape)
            
        from wavesim.engine.array import copy
        copy(a_cpu, out=a_padded)

        # ROI slices for later cropping
        roi = tuple(
            slice(bw[d, 0], -bw[d, 1] if bw[d, 1] > 0 else None)
            for d in range(ndim)
        )
    else:
        roi = tuple(
            slice(bw[d, 0], -bw[d, 1] if bw[d, 1] > 0 else None)
            for d in range(ndim)
        )

    # ------------------------------------------------------------------
    # 3. Create the Acoustic domain
    # ------------------------------------------------------------------
    domain = Acoustic(
        rho=rho_padded,
        c=c_padded,
        a=a_padded,
        frequency=frequency,
        pixel_size=pixel_size,
        periodic=periodic,
        staggered=staggered,
    )

    # ------------------------------------------------------------------
    # 4. Build the source SparseArray
    # ------------------------------------------------------------------
    top_left = [0] + [s.start for s in roi]  # component offset is 0
    shape = (4, *rho_padded.shape)

    c_dtype = np.complex64 if rho_padded.dtype == np.float32 else np.complex128
    data = []
    
    rho_cpu = np.asarray(rho)
    c_cpu = np.asarray(c)

    for s in sources:
        src_val = np.asarray(s[0], dtype=c_dtype)
        comp, x, y, z = s[1]
        
        # Extract the local region of rho and c matching the source shape
        slices = []
        for i, pos in enumerate((x, y, z)):
            if i < src_val.ndim:
                dim = src_val.shape[i]
                slices.append(slice(pos, pos + dim))
            else:
                slices.append(pos)
        slices = tuple(slices)
        
        rho_local = rho_cpu[slices]
        
        if comp in (0, 1, 2):
            # Velocity source: pre-scale to cancel domain.scale and apply Tl_v
            # Tl_v / (-domain.scale) = 1 / (1j * Tr_p) = -1j / Tr_p
            src_val = src_val * (-1j / domain.tr_p)
        elif comp == 3:
            # Pressure source: pre-scale to cancel domain.scale and apply Tl_p
            # Tl_p / (-domain.scale) = 1 / (1j * Tr_v) = -1j / Tr_v
            src_val = src_val * (-1j / domain.tr_v)
            
        data.append(factory(src_val, dtype=c_dtype))
    positions = [np.asarray(s[1]) + np.asarray(top_left) for s in sources]
    source = SparseArray(data, at=positions, shape=shape)



    # ------------------------------------------------------------------
    # 6. Run the solver
    # ------------------------------------------------------------------
    if display and callback is None:
        callback = AcousticDisplayCallback(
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
    u[0:3] *= domain.tr_v
    u[3]   *= domain.tr_p

    # ------------------------------------------------------------------
    # 8. Crop boundaries and squeeze singleton dimensions
    # ------------------------------------------------------------------
    if crop_boundaries:
        full_roi = (slice(None),) + roi
        u = u[*full_roi]

    # Always remove singleton spatial dimensions (e.g. Ny=1, Nz=1 in 1D sims)
    u = u.squeeze()

    return u, iterations, residual_norm
