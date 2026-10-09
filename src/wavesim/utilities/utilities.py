import numpy as np
from numpy.typing import NDArray
from typing import Sequence
from scipy.special import exp1

from wavesim.engine import Array, scalar, NumpyArray


def add_acoustic_absorbing_boundaries(
    rho: np.ndarray | Array,
    c: np.ndarray | Array,
    a: np.ndarray | Array,
    boundary_widths: int | np.ndarray,
    periodic: Sequence[bool] | None = None,
    pixel_size: float | None = None,
) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray], tuple[slice, ...]]:
    """Pad acoustic material arrays with an absorbing sponge layer.

    All arrays (rho, c, a) are edge-replicated to maintain perfectly matched
    impedance. Then, an artificial absorption ramp is added on top of the
    existing attenuation values `a` to create a sponge layer. The sponge
    uses a cubic profile ``(x/L)^3`` for optimal performance (zero entrance
    slope to minimize reflections).

    Args:
        rho: Mass density array (must be 3D).
        c: Sound speed array (must be 3D).
        a: Attenuation coefficient array (must be 3D).
        boundary_widths: Width of the absorbing boundaries as a scalar,
            (ndim,) array, or (ndim, 2) array of (left, right) per dimension.
        periodic: Boolean per axis. If ``True``, no boundary is added on
            that axis.
        pixel_size: Grid spacing in physical units. Required to auto-compute
            the optimal peak absorption as ``50 / (width_pixels * pixel_size)``.

    Returns:
        ``((rho_padded, c_padded, a_padded), roi)`` where ``roi`` is a tuple
        of :class:`slice` objects selecting the original interior region.
    """
    rho_np = rho.gather() if isinstance(rho, Array) else np.asarray(rho)
    c_np = c.gather() if isinstance(c, Array) else np.asarray(c)
    a_np = a.gather() if isinstance(a, Array) else np.asarray(a)

    ndim = rho_np.ndim
    if ndim != 3 or c_np.ndim != 3 or a_np.ndim != 3:
        raise ValueError("Arrays must be 3-dimensional")
    if rho_np.shape != c_np.shape or rho_np.shape != a_np.shape:
        raise ValueError("rho, c, and a must have the same shape")

    # --- 1. Normalise boundary_widths to (ndim, 2) int array ---
    bw = np.asarray(boundary_widths)
    if bw.ndim == 0:
        bw = np.full((ndim, 2), int(bw), dtype=int)
    elif bw.shape == (ndim,):
        bw = np.repeat(bw[:, None], 2, axis=1).astype(int)
    elif bw.shape == (ndim, 2):
        bw = bw.astype(int)
    else:
        raise ValueError(
            f"boundary_widths shape {bw.shape} is not valid; expected scalar, ({ndim},) or ({ndim}, 2)."
        )
    if periodic is not None:
        bw[np.asarray(periodic), :] = 0

    # --- 2. Edge-pad rho, c, and a ---
    pad_width = [(int(bw[d, 0]), int(bw[d, 1])) for d in range(ndim)]
    rho_p = np.pad(rho_np, pad_width, mode="edge")
    c_p = np.pad(c_np, pad_width, mode="edge")
    a_p = np.pad(a_np, pad_width, mode="edge").astype(np.float64)

    # --- 3. Add absorption sponge to 'a' ---
    for d in range(ndim):
        for side in range(2):
            w = bw[d, side]
            if w == 0:
                continue
            
            # Calibrate peak absorption
            if pixel_size is not None:
                L_m = w * pixel_size
                peak = 50.0 / L_m if L_m > 0 else 0.0
            else:
                peak = 1.0  # Fallback if pixel_size is omitted
            
            # Generate 1D cubic profile: (x/w)^3
            x = np.linspace(0.5, w - 0.5, w)
            ramp = ((x / w) ** 3) * peak
            if side == 0:
                # Left edge: ramp goes from strong at index 0 to weak at inner edge
                ramp = ramp[::-1]

            # Build slices selecting the boundary edge along dimension d
            slices = [slice(None)] * ndim
            if side == 0:
                slices[d] = slice(0, w)
            else:
                slices[d] = slice(a_p.shape[d] - w, None)
            slices = tuple(slices)

            # Reshape ramp for broadcasting along dimension d
            shape = [1] * ndim
            shape[d] = w
            ramp = ramp.reshape(shape)

            a_p[slices] = a_p[slices] + ramp

    # --- 4. Compute ROI slices (interior region in padded array) ---
    roi = tuple(
        slice(int(bw[d, 0]), rho_p.shape[d] - int(bw[d, 1]) if int(bw[d, 1]) > 0 else None)
        for d in range(ndim)
    )

    return (rho_p, c_p, a_p), roi

def add_pml_boundaries(
    rho: np.ndarray | Array,
    c: np.ndarray | Array,
    a: np.ndarray | Array,
    frequency: float,
    boundary_widths: int | np.ndarray,
    periodic: Sequence[bool] | None = None,
    pixel_size: float | None = None,
    sigma_max: float | None = None,
) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], tuple[slice, ...]]:
    """Pad acoustic material arrays and apply a Uniaxial PML (UPML) anisotropic transformation.

    Returns:
        ((rho_x, rho_y, rho_z, kappa), roi)
        Where each is a 3D padded array containing the UPML transformed anisotropic properties.
    """
    rho_np = rho.gather() if isinstance(rho, Array) else np.asarray(rho)
    c_np = c.gather() if isinstance(c, Array) else np.asarray(c)
    a_np = a.gather() if isinstance(a, Array) else np.asarray(a)

    ndim = rho_np.ndim
    if ndim not in (1, 2, 3):
        raise ValueError("Arrays must be 1, 2, or 3-dimensional for PML")

    # Normalise boundary_widths
    bw = np.asarray(boundary_widths)
    if bw.ndim == 0:
        bw = np.full((ndim, 2), int(bw), dtype=int)
    elif bw.shape == (ndim,):
        bw = np.repeat(bw[:, None], 2, axis=1).astype(int)
    elif bw.shape == (ndim, 2):
        bw = bw.astype(int)
    if periodic is not None:
        bw[np.asarray(periodic), :] = 0

    pad_width = [(int(bw[d, 0]), int(bw[d, 1])) for d in range(ndim)]
    rho_p = np.pad(rho_np, pad_width, mode="edge").astype(np.complex128)
    c_p = np.pad(c_np, pad_width, mode="edge")
    a_p = np.pad(a_np, pad_width, mode="edge").astype(np.float64)

    # Base kappa (scalar compressibility) including physical absorption a
    omega = 2.0 * np.pi * frequency
    delta = 2.0 * a_p * c_p / omega
    c2_complex = c_p**2 / (1.0 + 1j * delta)
    kappa_p = 1.0 / (rho_p * c2_complex)

    # Compute 1D stretching arrays S_x, S_y, S_z
    S_1d = []
    for d in range(ndim):
        N = rho_p.shape[d]
        s_d = np.ones(N, dtype=np.complex128)
        left_w = int(bw[d, 0])
        right_w = int(bw[d, 1])
        
        # Calculate optimal sigma_max if not provided
        # R = exp(-2 * sigma_max * L / (c * (m+1))) => sigma_max = -ln(R) * c * (m+1) / (2 * L)
        # Using m=3, R=1e-5 (theoretical reflection)
        c_max = float(np.max(c_np))
        m = 3.0
        R_err = 1e-5
        
        # Left boundary
        if left_w > 0:
            if sigma_max is None:
                L = left_w * (pixel_size if pixel_size is not None else 1.0)
                sigma_left_max = -np.log(R_err) * c_max * (m + 1) / (2.0 * L)
            else:
                sigma_left_max = sigma_max
            # Clamp to omega to prevent negative imaginary parts (gain) in corners
            sigma_left_max = min(sigma_left_max, 1.0 * omega)
            x_left = np.linspace(left_w, 1, left_w)
            sigma_left = sigma_left_max * (x_left / left_w)**m
            s_d[:left_w] += 1j * sigma_left / omega
            
        # Right boundary
        if right_w > 0:
            if sigma_max is None:
                L = right_w * (pixel_size if pixel_size is not None else 1.0)
                sigma_right_max = -np.log(R_err) * c_max * (m + 1) / (2.0 * L)
            else:
                sigma_right_max = sigma_max
            # Clamp to omega
            sigma_right_max = min(sigma_right_max, 1.0 * omega)
            x_right = np.linspace(1, right_w, right_w)
            sigma_right = sigma_right_max * (x_right / right_w)**m
            s_d[-right_w:] += 1j * sigma_right / omega
            
        # Reshape for broadcasting
        shape = [1] * ndim
        shape[d] = N
        S_1d.append(s_d.reshape(shape))
        
    sx = S_1d[0] if ndim >= 1 else 1.0
    sy = S_1d[1] if ndim >= 2 else 1.0
    sz = S_1d[2] if ndim >= 3 else 1.0
    
    # Calculate UPML anisotropic factors
    S_kappa = sx * sy * sz
    S_rho_x = sx / (sy * sz)
    
    # For unused transverse dimensions in 1D/2D, we MUST set the stretch to 1.0.
    # Otherwise, the 1/sx gain terms will poison the unused rho_y and rho_z tensors,
    # and the solver's preconditioner enclosing_circle() will see the gain and diverge
    # even though the physics kernels never actually access those dimensions.
    S_rho_y = sy / (sx * sz) if ndim >= 2 else 1.0
    S_rho_z = sz / (sx * sy) if ndim >= 3 else 1.0
    
    kappa_aniso = kappa_p * S_kappa
    rho_x = rho_p * S_rho_x
    rho_y = rho_p * S_rho_y
    rho_z = rho_p * S_rho_z

    roi = tuple(
        slice(int(bw[d, 0]), rho_p.shape[d] - int(bw[d, 1]) if int(bw[d, 1]) > 0 else None)
        for d in range(ndim)
    )

    return (rho_x, rho_y, rho_z, kappa_aniso), roi


def add_pmllike_boundaries(
    rho: np.ndarray | Array,
    c: np.ndarray | Array,
    a: np.ndarray | Array,
    frequency: float,
    boundary_widths: int | np.ndarray,
    periodic: Sequence[bool] | None = None,
    pixel_size: float | None = None,
    sigma_max: float | None = None,
) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], tuple[slice, ...]]:
    """Pad acoustic material arrays and apply an Impedance-Matched Isotropic Sponge layer.
    
    This matches the impedance of the boundary to the interior to prevent normal-incidence reflections,
    without introducing the negative imaginary parts (gain) that a true UPML creates.
    """
    rho_np = rho.gather() if isinstance(rho, Array) else np.asarray(rho)
    c_np = c.gather() if isinstance(c, Array) else np.asarray(c)
    a_np = a.gather() if isinstance(a, Array) else np.asarray(a)

    ndim = rho_np.ndim
    if ndim not in (1, 2, 3):
        raise ValueError("Arrays must be 1, 2, or 3-dimensional for PML-like")

    # Normalise boundary_widths
    bw = np.asarray(boundary_widths)
    if bw.ndim == 0:
        bw = np.full((ndim, 2), int(bw), dtype=int)
    elif bw.shape == (ndim,):
        bw = np.repeat(bw[:, None], 2, axis=1).astype(int)
    elif bw.shape == (ndim, 2):
        bw = bw.astype(int)
    if periodic is not None:
        bw[np.asarray(periodic), :] = 0

    pad_width = [(int(bw[d, 0]), int(bw[d, 1])) for d in range(ndim)]
    rho_p = np.pad(rho_np, pad_width, mode="edge").astype(np.complex128)
    c_p = np.pad(c_np, pad_width, mode="edge")
    a_p = np.pad(a_np, pad_width, mode="edge").astype(np.float64)

    # Base kappa (scalar compressibility) including physical absorption a
    omega = 2.0 * np.pi * frequency
    delta = 2.0 * a_p * c_p / omega
    c2_complex = c_p**2 / (1.0 + 1j * delta)
    kappa_p = 1.0 / (rho_p * c2_complex)

    # Compute 1D stretching arrays S_x, S_y, S_z
    S_1d = []
    for d in range(ndim):
        N = rho_p.shape[d]
        s_d = np.ones(N, dtype=np.complex128)
        left_w = int(bw[d, 0])
        right_w = int(bw[d, 1])
        
        c_max = float(np.max(c_np))
        m = 3.0
        R_err = 1e-5
        
        # Left boundary
        if left_w > 0:
            if sigma_max is None:
                L = left_w * (pixel_size if pixel_size is not None else 1.0)
                sigma_left_max = -np.log(R_err) * c_max * (m + 1) / (2.0 * L)
            else:
                sigma_left_max = sigma_max
            # Clamp to omega
            sigma_left_max = min(sigma_left_max, 1.0 * omega)
            x_left = np.linspace(left_w, 1, left_w)
            sigma_left = sigma_left_max * (x_left / left_w)**m
            s_d[:left_w] += 1j * sigma_left / omega
            
        # Right boundary
        if right_w > 0:
            if sigma_max is None:
                L = right_w * (pixel_size if pixel_size is not None else 1.0)
                sigma_right_max = -np.log(R_err) * c_max * (m + 1) / (2.0 * L)
            else:
                sigma_right_max = sigma_max
            # Clamp to omega
            sigma_right_max = min(sigma_right_max, 1.0 * omega)
            x_right = np.linspace(1, right_w, right_w)
            sigma_right = sigma_right_max * (x_right / right_w)**m
            s_d[-right_w:] += 1j * sigma_right / omega
            
        shape = [1] * ndim
        shape[d] = N
        S_1d.append(s_d.reshape(shape))
        
    sx = S_1d[0] if ndim >= 1 else 1.0
    sy = S_1d[1] if ndim >= 2 else 1.0
    sz = S_1d[2] if ndim >= 3 else 1.0
    
    # Calculate isotropic PML-like factor (impedance matched)
    # We multiply BOTH kappa and all active rho components by this SAME factor
    S_iso = sx * sy * sz
    
    kappa_iso = kappa_p * S_iso
    rho_x = rho_p * S_iso
    rho_y = rho_p * S_iso if ndim >= 2 else 1.0
    rho_z = rho_p * S_iso if ndim >= 3 else 1.0

    roi = tuple(
        slice(int(bw[d, 0]), rho_p.shape[d] - int(bw[d, 1]) if int(bw[d, 1]) > 0 else None)
        for d in range(ndim)
    )

    return (rho_x, rho_y, rho_z, kappa_iso), roi


def add_pmllike_angle_boundaries(
    rho: np.ndarray | Array,
    c: np.ndarray | Array,
    a: np.ndarray | Array,
    frequency: float,
    boundary_widths: int | np.ndarray,
    periodic: Sequence[bool] | None = None,
    pixel_size: float | None = None,
    sigma_max: float | None = None,
    tuning_angle_deg: float = 45.0,
) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], tuple[slice, ...]]:
    """Pad acoustic material arrays and apply an Angle-Tuned Isotropic Sponge layer.
    
    This matches the impedance of the boundary to the interior to prevent reflections
    at a specific grazing angle (tuning_angle_deg) instead of normal incidence.
    It is strictly passive.
    """
    rho_np = rho.gather() if isinstance(rho, Array) else np.asarray(rho)
    c_np = c.gather() if isinstance(c, Array) else np.asarray(c)
    a_np = a.gather() if isinstance(a, Array) else np.asarray(a)

    ndim = rho_np.ndim
    if ndim not in (1, 2, 3):
        raise ValueError("Arrays must be 1, 2, or 3-dimensional for PML-like-angle")

    # Normalise boundary_widths
    bw = np.asarray(boundary_widths)
    if bw.ndim == 0:
        bw = np.full((ndim, 2), int(bw), dtype=int)
    elif bw.shape == (ndim,):
        bw = np.repeat(bw[:, None], 2, axis=1).astype(int)
    elif bw.shape == (ndim, 2):
        bw = bw.astype(int)
    if periodic is not None:
        bw[np.asarray(periodic), :] = 0

    pad_width = [(int(bw[d, 0]), int(bw[d, 1])) for d in range(ndim)]
    rho_p = np.pad(rho_np, pad_width, mode="edge").astype(np.complex128)
    c_p = np.pad(c_np, pad_width, mode="edge")
    a_p = np.pad(a_np, pad_width, mode="edge").astype(np.float64)

    # Base kappa (scalar compressibility) including physical absorption a
    omega = 2.0 * np.pi * frequency
    delta = 2.0 * a_p * c_p / omega
    c2_complex = c_p**2 / (1.0 + 1j * delta)
    kappa_p = 1.0 / (rho_p * c2_complex)

    # Compute 1D stretching arrays S_x, S_y, S_z
    S_1d = []
    for d in range(ndim):
        N = rho_p.shape[d]
        s_d = np.ones(N, dtype=np.complex128)
        left_w = int(bw[d, 0])
        right_w = int(bw[d, 1])
        
        c_max = float(np.max(c_np))
        m = 3.0
        R_err = 1e-5
        
        if left_w > 0:
            if sigma_max is None:
                L = left_w * (pixel_size if pixel_size is not None else 1.0)
                sigma_left_max = -np.log(R_err) * c_max * (m + 1) / (2.0 * L)
            else:
                sigma_left_max = sigma_max
            sigma_left_max = min(sigma_left_max, 1.0 * omega)
            x_left = np.linspace(left_w, 1, left_w)
            sigma_left = sigma_left_max * (x_left / left_w)**m
            s_d[:left_w] += 1j * sigma_left / omega
            
        if right_w > 0:
            if sigma_max is None:
                L = right_w * (pixel_size if pixel_size is not None else 1.0)
                sigma_right_max = -np.log(R_err) * c_max * (m + 1) / (2.0 * L)
            else:
                sigma_right_max = sigma_max
            sigma_right_max = min(sigma_right_max, 1.0 * omega)
            x_right = np.linspace(1, right_w, right_w)
            sigma_right = sigma_right_max * (x_right / right_w)**m
            s_d[-right_w:] += 1j * sigma_right / omega
            
        shape = [1] * ndim
        shape[d] = N
        S_1d.append(s_d.reshape(shape))
        
    sx = S_1d[0] if ndim >= 1 else 1.0
    sy = S_1d[1] if ndim >= 2 else 1.0
    sz = S_1d[2] if ndim >= 3 else 1.0
    
    # Base isotropic stretching (we apply this to kappa)
    S_kappa = sx * sy * sz
    
    # Angle tuning math for S_rho
    theta = np.deg2rad(tuning_angle_deg)
    cos2 = np.cos(theta)**2
    sin2_2theta = np.sin(2.0 * theta)**2
    
    # The equation for S_rho is a quadratic: cos^2(theta)*S_rho^2 - S_kappa*S_rho + sin^2(theta) = 0
    # This always yields two roots. One has a positive imaginary part (passive), one has negative (gain).
    inner_root = np.sqrt(S_kappa**2 - sin2_2theta)
    
    S_rho_plus = (S_kappa + inner_root) / (2.0 * cos2)
    S_rho_minus = (S_kappa - inner_root) / (2.0 * cos2)
    
    # We must explicitly select the passive root to prevent gain, especially in 2D/3D corners 
    # where S_kappa^2 can wrap around the complex plane and flip the sign of np.sqrt()
    # Note: Use >= to ensure we pick the correct root at K=0 where both imag parts are 0
    S_rho = np.where(S_rho_plus.imag >= S_rho_minus.imag, S_rho_plus, S_rho_minus)
    
    kappa_iso = kappa_p * S_kappa
    rho_x = rho_p * S_rho
    rho_y = rho_p * S_rho if ndim >= 2 else 1.0
    rho_z = rho_p * S_rho if ndim >= 3 else 1.0

    roi = tuple(
        slice(int(bw[d, 0]), rho_p.shape[d] - int(bw[d, 1]) if int(bw[d, 1]) > 0 else None)
        for d in range(ndim)
    )

    return (rho_x, rho_y, rho_z, kappa_iso), roi


def normalize(
    x: NDArray[np.number], min_val: float | None = None, max_val: float | None = None, a: float = 0, b: float = 1
) -> NDArray[np.number]:
    """Normalize x to the range [a, b]

    :param x: Input array
    :param min_val: Minimum value (of x)
    :param max_val: Maximum value (of x)
    :param a: Lower bound for normalization
    :param b: Upper bound for normalization
    :return: Normalized x
    """
    if min_val is None:
        min_val = x.min()
    if max_val is None:
        max_val = x.max()
    normalized_x = (x - min_val) / (max_val - min_val) * (b - a) + a  # type: ignore
    return normalized_x


def laplace_kernel_1d(pixel_size: float, length: int) -> NDArray[np.float64]:
    """Compute the kernel for the Laplace operator

    This function computes the exact Laplace kernel that corresponds to the second derivative of a sinc basis function,
    and then truncates it to a finite length. The truncation is done in such a way that the kernel still has
    an average value of zero, meaning that operating on a constant function will yield zero.

    Returns:
        The kernel for the Laplace operator in real space.
        The elements at negative positions are wrapped to the end of the array.
    """

    # original way (introduces wrapping artifacts in the kernel)
    # return -self.coordinates_f(dim) ** 2

    if length == 1:
        return np.zeros((1,))

    # x = [0, π, 2π .... -2π, -π]
    x = np.fft.fftfreq(length, 1 / (np.pi * length))

    # x_kernel = 2.0 * c / x**2 - 2.0 * s / x**3 + s / x
    # with all s=sin(x)=0
    x[0] = 1  # prevent division by 0
    x_kernel = 2.0 * np.cos(x) / x**2
    x_kernel[0] = 1.0 / 3.0  # remove singularity at x=0
    x_kernel *= -np.pi**2 / pixel_size**2

    # adjust end point(s) to ensure the kernel has an average value of zero
    # todo: find a more elegant way to do this
    if length % 2 == 0:
        x_kernel[length // 2] -= np.sum(x_kernel)  # even length, adjust only the furthest end point
    else:
        # odd length, adjust the two end points so the mean is exactly zero.
        x_kernel[length // 2 : length // 2 + 2] -= 0.5 * np.sum(x_kernel)

    return x_kernel


def _ulp(a: np.ndarray) -> float:
    """Returns the epsilon (machine precision error) for the data type of `a`"""
    try:
        if a.dtype.kind == "i":  # for integer numbers, return 0
            return 0.0
        finfo = np.finfo(a.dtype)
        exponent = np.ceil(np.log2(np.abs(a).max()))
        return float(finfo.eps) * 2.0 ** np.clip(exponent, finfo.minexp, finfo.maxexp)
    except ValueError:
        return 0.0


def plot_difference(a: NDArray[np.number], b: NDArray[np.number], tolerance: float | np.ndarray):
    """Plot the difference between two arrays and the tolerance"""
    # take a cross section along the longest axis
    section = list(s // 2 for s in a.shape)
    if len(section) > 0:
        longest = np.argmax(a.shape)
        section[longest] = slice(None)
    a = a[*section]
    b = b[*section]
    if isinstance(tolerance, np.ndarray):
        tolerance = tolerance[*section]
    else:
        tolerance = np.full_like(a, tolerance)

    import matplotlib.pyplot as plt

    plt.subplot(2, 1, 1)
    plt.plot(a.real, label="a.real")
    plt.plot(b.real, label="b.real")
    plt.plot(a.imag, label="a.imag")
    plt.plot(b.imag, label="b.imag")
    plt.legend()

    plt.subplot(2, 1, 2)
    plt.plot(np.abs(a - b), label="|a-b|")
    plt.plot(np.arange(a.size), tolerance, label="tolerance")
    plt.legend()
    plt.show()


def all_close(
    a: Array | np.ndarray | scalar, b: Array | np.ndarray | scalar, rtol=0.0, atol=0.0, ulptol=100, plot=False
):
    """Check if two tensors are close to each other.

    Condition: |a-b| <= atol + rtol * maximum(|b|,|a|) + ulptol * ulp
    Where ulp is the size of the smallest representable difference between two numbers of magnitude ~max(|b[...]|)
    Args:
        a: First tensor
        b: Second tensor
        rtol: Relative tolerance
        atol: Absolute tolerance
        ulptol: Tolerance in units of the smallest representable difference between two numbers
        plot: If True, plot the difference between the two arrays if it exceeds the tolerances
    """
    a = a.gather() if isinstance(a, Array) else np.asarray(a)
    b = b.gather() if isinstance(b, Array) else np.asarray(b)
    try:
        np.broadcast_shapes(a.shape, b.shape)
    except ValueError:
        print(f"Shapes do not match: {a.shape} != {b.shape}")
        return False
    if a.size == 0 and b.size == 0:
        return True

    # compute the size of a single ULP
    ab_max = np.maximum(np.abs(a), np.abs(b))  # max |a|, |b| for each element
    ulp = np.maximum(_ulp(a), _ulp(b))
    tolerance = atol + rtol * ab_max + ulptol * ulp  # tolerance per element
    diff = np.abs(a - b)
    if np.any(diff > tolerance) or np.isnan(diff).any():
        abs_err = diff.max().item()
        rel_err = (diff / ab_max).max()
        print(f"\nabsolute error {abs_err} = {abs_err / ulp} ulp\nrelative error {rel_err}")
        if plot:
            plot_difference(a, b, tolerance)
        return False
    else:
        return True


def full_matrix(operator):
    """Converts operator to a 2D square matrix of size np.prod(d) x np.prod(d)

    :param operator: Operator to convert to a matrix. This function must be able to accept a 0 scalar, and
        return a vector of the size and data type of the domain.
    """
    # apply the operator to 0 so that we can get size and data type
    test = operator(0.0)
    shape = test.shape
    nf = np.prod(shape)

    # construct matrix and source
    M = np.zeros((nf, nf), dtype=test.dtype)
    b_data = np.zeros(shape, dtype=test.dtype)
    b = NumpyArray(b_data, dtype=test.dtype)
    for i in range(nf):
        b_data.ravel()[i] = 1
        M[:, i] = operator(b).gather().ravel()
        b_data.ravel()[i] = 0

    return M


def max_abs_error(e, e_true):
    """(Normalized) Maximum Absolute Error (MAE) ||e-e_true||_{inf} / ||e_true||

    :param e: Computed field
    :param e_true: True field
    :return: (Normalized) MAE
    """
    return np.max(np.abs(e - e_true)) / np.linalg.norm(e_true)


def max_relative_error(e, e_true):
    """Computes the maximum error, normalized by the rms of the true field

    :param e: Computed field
    :param e_true: True field
    :return: (Normalized) Maximum Relative Error
    """
    return np.max(np.abs(e - e_true)) / np.sqrt(np.mean(np.abs(e_true) ** 2))


def relative_error(e, e_true):
    """Relative error ``⟨|e-e_true|^2⟩ / ⟨|e_true|^2⟩``

    todo: remove? this may return nan, and is instable if e_true = 0

    :param e: Computed field
    :param e_true: True field
    :return: Relative Error
    """
    return np.nanmean(np.abs(e - e_true) ** 2) / np.nanmean(np.abs(e_true) ** 2)


def plot_fields(u, u_ref, re=None, normalize_u=True):
    """Plot the computed field u and the reference field u_ref.
    If u and u_ref are 1D arrays, the real and imaginary parts are plotted separately.
    If u and u_ref are 2D arrays, the absolute values are plotted.
    If u and u_ref are 3D arrays, the central slice is plotted.
    If normalize_u is True, the values are normalized to the same range.
    The relative error is (computed, if needed, and) displayed.
    """
    import matplotlib.pyplot as plt

    re = relative_error(u, u_ref) if re is None else re

    if u.ndim == 1 and u_ref.ndim == 1:
        plt.subplot(211)
        plt.plot(u_ref.real, label="Reference")
        plt.plot(u.real, label="Computed")
        plt.plot((u_ref.real - u.real) * 10, label="Difference x 10")
        plt.legend()
        plt.title(f"Real part (RE = {relative_error(u.real, u_ref.real):.2e})")
        plt.grid()

        plt.subplot(212)
        plt.plot(u_ref.imag, label="Reference")
        plt.plot(u.imag, label="Computed")
        plt.plot((u_ref.imag - u.imag) * 10, label="Difference x 10")
        plt.legend()
        plt.title(f"Imaginary part (RE = {relative_error(u.imag, u_ref.imag):.2e})")
        plt.grid()

        plt.suptitle(f"Relative error (RE) = {re:.2e}")
        plt.tight_layout()
        plt.show()
    else:
        if u.ndim == 4 and u_ref.ndim == 4:
            u = u[0, ...]
            u_ref = u_ref[0, ...]

        if u.ndim == 3 and u_ref.ndim == 3:
            u = u[u.shape[0] // 2, ...]
            u_ref = u_ref[u_ref.shape[0] // 2, ...]

        u = np.abs(u)
        u_ref = np.abs(u_ref)
        if normalize_u:
            min_val = min(np.min(u), np.min(u_ref))
            max_val = max(np.max(u), np.max(u_ref))
            a = 0
            b = 1
            u = normalize(u, min_val, max_val, a, b)
            u_ref = normalize(u_ref, min_val, max_val, a, b)
        else:
            a = None
            b = None

        plt.figure(figsize=(10, 5))
        plt.subplot(121)
        plt.imshow(u_ref, cmap="hot_r", vmin=a, vmax=b)
        plt.colorbar(fraction=0.046, pad=0.04)
        plt.title("Reference")

        plt.subplot(122)
        plt.imshow(u, cmap="hot_r", vmin=a, vmax=b)
        plt.colorbar(fraction=0.046, pad=0.04)
        plt.title("Computed")

        plt.suptitle(f"Relative error (RE) = {re:.2e}")
        plt.tight_layout()
        plt.show()


def relative_error_check(e, e_true, threshold=1.0e-3, plot=True):
    """Check if the relative error exceeds the threshold

    :param e: Computed field
    :param e_true: True field
    :param threshold: Threshold for the relative error
    :param plot: If True, plot the two arrays if the relative error exceeds the threshold
    :return: True if the relative error exceeds the threshold
    """
    re = relative_error(e, e_true)
    if re > threshold:
        print(f"Relative error {re:.2e} higher than threshold {threshold:.2e}")
        if plot:
            plot_fields(e, e_true, normalize_u=False)
        return False
    else:
        return True


def bandlimited_greens_shape(x, k, h, derivative=False):
    """
    Computes the dimensionless bandlimited shape function F(x) corresponding to the
    convolution of the continuous Green's function exp(ik|x|) with a sinc source sinc(pi x / h).
    
    If derivative=True, returns the spatial derivative F'(x) which corresponds to the
    velocity field.
    """
    x_abs = np.abs(np.asarray(x))
    phi = k * x_abs
    
    T1_part1 = exp1(1.0j * (k - np.pi / h) * x_abs)
    T1_part2 = exp1(1.0j * (k + np.pi / h) * x_abs)
    T1 = np.exp(1.0j * phi) * (T1_part1 - T1_part2)
    
    T2_part1 = -exp1(-1.0j * (k - np.pi / h) * x_abs)
    T2_part2 = exp1(-1.0j * (k + np.pi / h) * x_abs)
    T2 = np.exp(-1.0j * phi) * (T2_part1 + T2_part2)
    
    if derivative:
        F_prime_abs = 1.0j * k * (np.exp(1.0j * phi) + 1.0j / (2 * np.pi) * (T1 + T2))
        return np.sign(x) * F_prime_abs
    else:
        F = np.exp(1.0j * phi) + 1.0j / (2 * np.pi) * (T1 - T2)
        small = x_abs < 1.0e-10
        F[small] = 1 + 2j / np.pi * np.arctanh(h * k / np.pi)
        return F


def analytical_solution(x: np.ndarray, wavelength: float):
    """Compute analytic solution for 1D propagation in a homogeneous medium with refractive index 1

    The source is a sinc function centered at x=0

    Args:
        x: 1D array of positions to compute the solution at. Must be equally spaced and increasing
        wavelength: Wavelength
    """
    x = np.abs(np.asarray(x))
    h = np.abs(x[1] - x[0])  # pixel_size
    k = 2.0 * np.pi / wavelength
    phi = k * x

    u_theory = 1.0j * h / (2 * k) * np.exp(1.0j * phi) - h / (4 * np.pi * k) * (  # propagating plane wave
        np.exp(1.0j * phi) * (exp1(1.0j * (k - np.pi / h) * x) - exp1(1.0j * (k + np.pi / h) * x))
        - np.exp(-1.0j * phi) * (-exp1(-1.0j * (k - np.pi / h) * x) + exp1(-1.0j * (k + np.pi / h) * x))
    )
    small = np.abs(k * x) < 1.0e-10  # special case for values close to 0
    u_theory[small] = 1.0j * h / (2 * k) * (1 + 2j * np.arctanh(h * k / np.pi) / np.pi)  # exact value at 0.
    return u_theory


def get_staggered_coordinates(
    shape: tuple[int, ...], pixel_size: float, dim: int, coordinate_type: str = "linear"
) -> np.ndarray:
    """Returns the real-space coordinates along the specified dimension,
    shifted by +1/2 pixel.

    This corresponds to the physical location of the staggered velocity
    component along this dimension in the Acoustic domain.
    """
    x = pixel_size * np.arange(shape[dim])
    if coordinate_type == "periodic":
        x -= pixel_size * (shape[dim] // 2)
        x = np.fft.ifftshift(x)
    elif coordinate_type == "centered":
        x -= pixel_size * (shape[dim] // 2)
    elif coordinate_type == "linear":
        pass
    else:
        raise ValueError(f"Unknown type {coordinate_type}")

    # Add the +1/2 pixel staggered shift
    x += 0.5 * pixel_size

    # Reshape for broadcasting (similar to Domain.coordinates)
    _shapes = [[-1, 1, 1], [1, -1, 1], [1, 1, -1]]
    if len(shape) <= 3 and dim < 3:
        return x.reshape(_shapes[dim])
    return x


def acoustic_1d_homogeneous_pressure_analytical(x, frequency, c, rho, pixel_size):
    """Analytical 1D acoustic pressure for a unit point source in a homogeneous medium.

    Leading-order continuous Green's function, adjusted for a discrete (pixel)
    source of amplitude 1.

    Args:
        x:          1D array of positions centred at the source (metres).
                    x = 0 is the source location.
        frequency:  temporal frequency (Hz)
        c:          speed of sound (m/s)
        rho:        mass density (kg/m³)
        pixel_size: grid spacing h (metres)

    Returns:
        p_ref: complex ndarray, shape matching x
    """
    k = 2.0 * np.pi * frequency / c
    # In Wavesim, the acoustic equations use the e^{-iωt} time convention.
    # The outgoing Green's function is e^{+ik|x|}.
    # We apply the bandlimited shape function to account for the discrete grid.
    F = bandlimited_greens_shape(x, k, pixel_size, derivative=False)
    return (rho * c * pixel_size / 2.0) * F


def acoustic_1d_homogeneous_velocity_analytical(x, frequency, c, rho, pixel_size):
    """Analytical 1D acoustic x-velocity for a unit point source in a homogeneous medium.

    Derived from acoustic_1d_homogeneous_pressure_analytical via vx = 1/(iωρ) dp/dx = -i/(ωρ) dp/dx.
    Uses the e^{-iωt} time convention (outgoing waves as e^{+ikx}).

    Note: on a staggered grid, vx lives at positions x + pixel_size/2, not x.

    Args:
        x:          1D array of positions (metres), centred at source.
        frequency:  temporal frequency (Hz)
        c:          speed of sound (m/s)
        rho:        mass density (kg/m³)
        pixel_size: grid spacing h (metres)

    Returns:
        vx_ref: complex ndarray, shape matching x
    """
    k = 2.0 * np.pi * frequency / c
    # The true velocity is proportional to the spatial derivative of pressure.
    # v_x = -i / (omega * rho) * dp/dx
    F_prime = bandlimited_greens_shape(x, k, pixel_size, derivative=True)
    return -1.0j * pixel_size / (2.0 * k) * F_prime


def acoustic_1d_heterogeneous_pressure_analytical(x, frequency, c1, rho1, c2, rho2, x_interface, pixel_size):
    """Analytical 1D acoustic pressure for a point source in a two-layer medium.

    Source is at x=0 (beginning of region 1). The interface between the two
    media is at x = x_interface.

    Region 1 (0 <= x <= x_interface): density rho1, sound speed c1.
    Region 2 (x > x_interface):       density rho2, sound speed c2.

    Uses the e^{-iωt} time convention (outgoing waves as e^{+ikx}).
    This matches the WaveSim acoustic solver convention.

    The pressure reflection and transmission coefficients are derived from
    impedance mismatch at the interface:
        r = (Z2 - Z1) / (Z2 + Z1)
        t = 2*Z2 / (Z2 + Z1)

    Args:
        x:            1D array of positions (metres), starting from source at x=0.
        frequency:    temporal frequency (Hz)
        c1:           speed of sound in region 1 (m/s)
        rho1:         mass density in region 1 (kg/m³)
        c2:           speed of sound in region 2 (m/s)
        rho2:         mass density in region 2 (kg/m³)
        x_interface:  position of the interface (metres)
        pixel_size:   grid spacing h (metres)

    Returns:
        p_ref:   complex ndarray, piecewise analytical pressure field
        r_coeff: pressure reflection coefficient
        t_coeff: pressure transmission coefficient
    """
    k1 = 2.0 * np.pi * frequency / c1
    k2 = 2.0 * np.pi * frequency / c2
    Z1 = rho1 * c1
    Z2 = rho2 * c2

    r_coeff = (Z2 - Z1) / (Z2 + Z1)
    t_coeff = 2.0 * Z2 / (Z2 + Z1)

    p0 = rho1 * c1 * pixel_size / 2.0  # Green's function amplitude

    p_ref = np.zeros_like(x, dtype=np.complex128)

    mask1 = x <= x_interface
    mask2 = x > x_interface

    # e^{-iωt} convention: outgoing waves go as exp(+ikx).
    # Incident wave (going right): exp(+ik1*x) replaced by bandlimited shape F(x)
    # Reflected wave (going left): r * exp(-ik1*(x - 2*x_interface)) = r * exp(+ik1*(2*x_interface - x))
    # replaced by r * F(2*x_interface - x)
    # Region 1: incident + reflected wave
    F_incident = bandlimited_greens_shape(x[mask1], k1, pixel_size, derivative=False)
    F_reflected = bandlimited_greens_shape(2.0 * x_interface - x[mask1], k1, pixel_size, derivative=False)
    p_ref[mask1] = p0 * (F_incident + r_coeff * F_reflected)

    # Region 2: transmitted wave (going right), with phase accumulated to interface in region 1
    # For x > x_interface, the field is essentially in the far-field of the sinc source, so continuous Green's function is sufficient.
    p_ref[mask2] = t_coeff * p0 * np.exp(1j * k1 * x_interface) * np.exp(1j * k2 * (x[mask2] - x_interface))

    return p_ref, r_coeff, t_coeff


def acoustic_3d_sphere_analytical(
    X_grid,
    Y_grid,
    frequency,
    c_background,
    rho_background,
    c_sphere,
    rho_sphere,
    R_sphere,
    source_y,
    n_terms=150,
):
    """Analytical Mie-series solution for acoustic scattering from a fluid sphere.

    Computes the total pressure field (incident + scattered outside; refracted
    inside) due to a point source, based on the Anderson (1950) series expansion.

    The coordinate system is centred on the sphere. The point source is located
    at (x=0, y=source_y, z=0) and emits a spherical wave at angular frequency
    omega = 2*pi*frequency.

    Uses the e^{-iωt} time convention (outgoing waves as e^{+ikr}).

    Args:
        X_grid:         2D array of x-coordinates, centred on sphere (metres).
        Y_grid:         2D array of y-coordinates, centred on sphere (metres).
        frequency:      temporal frequency (Hz).
        c_background:   speed of sound outside the sphere (m/s).
        rho_background: mass density outside the sphere (kg/m³).
        c_sphere:       speed of sound inside the sphere (m/s).
        rho_sphere:     mass density inside the sphere (kg/m³).
        R_sphere:       radius of the sphere (metres).
        source_y:       y-coordinate of the point source (metres).  Must be
                        outside the sphere, i.e. |source_y| > R_sphere.
        n_terms:        number of terms in the Mie series (default 150).
                        Increase for higher ka (larger sphere or frequency).

    Returns:
        p_total:  complex 2D array, same shape as X_grid, with the total
                  pressure field.  Inside the sphere: refracted wave only.
                  Outside: incident + scattered wave.
        p_inc:    complex 2D array, incident field from the point source alone
                  (valid everywhere outside the sphere).
        p_scat:   complex 2D array, scattered field (non-zero only outside sphere).
        p_int:    complex 2D array, interior field (non-zero only inside sphere).
    """
    from scipy.special import spherical_jn, spherical_yn, lpmv

    # ------------------------------------------------------------------ #
    #  Spherical Bessel / Hankel helpers (local to this function)         #
    # ------------------------------------------------------------------ #
    def _jn(n, x):
        x = np.asarray(x, dtype=np.float64)
        out = np.zeros_like(x, dtype=np.complex128)
        mask = x != 0
        out[mask] = spherical_jn(n, x[mask]).astype(np.complex128)
        if n == 0:
            out[~mask] = 1.0
        return out

    def _yn(n, x):
        x = np.asarray(x, dtype=np.float64)
        out = np.full_like(x, np.nan, dtype=np.complex128)
        mask = x != 0
        out[mask] = spherical_yn(n, x[mask]).astype(np.complex128)
        return out

    def _hn(n, x):
        return _jn(n, x) + 1j * _yn(n, x)

    def _djn(n, x):
        if n == 0:
            return -_jn(1, x)
        return _jn(n - 1, x) - (n + 1) / np.where(x == 0, 1, x) * _jn(n, x)

    def _dhn(n, x):
        if n == 0:
            return -_hn(1, x)
        return _hn(n - 1, x) - (n + 1) / np.where(x == 0, 1, x) * _hn(n, x)

    # ------------------------------------------------------------------ #
    #  Wave numbers and geometry                                           #
    # ------------------------------------------------------------------ #
    omega = 2.0 * np.pi * frequency
    k_out = omega / c_background
    k_in = omega / c_sphere

    # Impedance contrast factor that appears in the boundary conditions
    alpha = (k_in * rho_background) / (k_out * rho_sphere)

    # Dimensionless size parameters evaluated at the sphere surface
    ka = k_out * R_sphere
    kpa = k_in * R_sphere
    krs = k_out * np.abs(source_y)  # source distance from sphere centre

    # Radial distance and polar angle cos(θ) from sphere centre
    r_grid = np.sqrt(X_grid**2 + Y_grid**2)
    cos_theta = np.where(r_grid == 0, 0.0, Y_grid / r_grid)

    mask_in = r_grid <= R_sphere
    mask_out = ~mask_in

    # ------------------------------------------------------------------ #
    #  Mie series summation                                               #
    # ------------------------------------------------------------------ #
    p_scat = np.zeros_like(X_grid, dtype=np.complex128)
    p_int = np.zeros_like(X_grid, dtype=np.complex128)

    P0 = 1.0  # normalised source amplitude

    for n in range(n_terms + 1):
        # Bessel / Hankel values at the sphere surface
        jn_ka = _jn(n, np.array([ka]))[0]
        djn_ka = _djn(n, np.array([ka]))[0]
        jn_kpa = _jn(n, np.array([kpa]))[0]
        djn_kpa = _djn(n, np.array([kpa]))[0]
        hn_ka = _hn(n, np.array([ka]))[0]
        dhn_ka = _dhn(n, np.array([ka]))[0]
        hn_krs = _hn(n, np.array([krs]))[0]

        # Common denominator for An and Cn
        den = dhn_ka * jn_kpa - alpha * djn_kpa * hn_ka

        # Incident-wave coupling coefficient for this mode
        inc_coeff = P0 * (1j * k_out / (4.0 * np.pi)) * (2 * n + 1) * hn_krs

        # Anderson scattering coefficient A_n
        num_A = alpha * djn_kpa * jn_ka - djn_ka * jn_kpa
        An = inc_coeff * (num_A / den)

        # Anderson interior coefficient C_n
        num_C = inc_coeff * (jn_ka * dhn_ka - djn_ka * hn_ka)
        Cn = num_C / den

        # Legendre polynomial P_n(cos θ)
        Pn = lpmv(0, n, cos_theta)

        # Accumulate contributions on the two regions
        p_scat[mask_out] += An * _hn(n, k_out * r_grid[mask_out]) * Pn[mask_out]
        p_int[mask_in] += Cn * _jn(n, k_in * r_grid[mask_in]) * Pn[mask_in]

    # ------------------------------------------------------------------ #
    #  Incident field (3D point-source Green's function)                  #
    # ------------------------------------------------------------------ #
    dist_src = np.sqrt(X_grid**2 + (Y_grid - source_y) ** 2)
    # Avoid division by zero exactly at the source
    dist_src = np.where(dist_src == 0, np.finfo(float).tiny, dist_src)
    p_inc = P0 * np.exp(1j * k_out * dist_src) / (4.0 * np.pi * dist_src)

    # ------------------------------------------------------------------ #
    #  Assemble total field                                               #
    # ------------------------------------------------------------------ #
    p_total = np.zeros_like(X_grid, dtype=np.complex128)
    p_total[mask_out] = p_inc[mask_out] + p_scat[mask_out]
    p_total[mask_in] = p_int[mask_in]

    return p_total, p_inc, p_scat, p_int
