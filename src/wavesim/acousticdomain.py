import numpy as np
import numba

try:
    import cupy
    _CUPY_AVAILABLE = True
except ImportError:
    cupy = None
    _CUPY_AVAILABLE = False

from wavesim.engine import (
    dispatch,
    NumpyArray,
    Array,
    CupyArray,
    as_complex,
    new_like,
    multiply,
    fft,
    copy,
    ifft,
)
from .domain import Domain


class Acoustic(Domain):
    """
    Time-harmonic acoustic wave equation for inhomogeneous media.

    Solves a 4-component system coupling velocity (vx, vy, vz) and pressure (p).

    The state vector is x = (vx, vy, vz, p).
    """

    def __init__(
        self,
        *,
        rho: Array,
        c: Array,
        a: Array,
        frequency: float,
        pixel_size: float,
        periodic: tuple[bool, ...] = (True, True, True),
        V_max: float = 0.95,
    ):
        # --- Validate shapes ---
        if rho.shape != c.shape or rho.shape != a.shape:
            raise ValueError(
                f"rho, c, and a must have the same shape. "
                f"Got rho={rho.shape}, c={c.shape}, a={a.shape}"
            )

        # --- 4-component state vector: (vx, vy, vz, p) ---
        vector_shape = (4, *rho.shape)
        allocator = rho.factory().to_complex()
        allocator.arguments["shape"] = vector_shape

        # --- Angular frequency ---
        self.omega = 2.0 * np.pi * frequency
        self.frequency = frequency

        super().__init__(
            shape=rho.shape,
            pixel_size=pixel_size,
            allocator=allocator,
            periodic=periodic,
        )

        # =====================================================================
        # 1. Compute raw potentials  
        # =====================================================================
        rho = as_complex(rho)
        c = as_complex(c)
        a = as_complex(a)

        rho_data = rho.gather()
        c_data = c.gather()
        a_data = a.gather()

        # Complex sound speed with absorption
        delta = 2.0 * a_data * c_data / self.omega
        c2_complex = c_data**2 / (1.0 - 1j * delta)
        kappa_data = 1.0 / (rho_data * c2_complex)

        V_rho = 1j * self.omega * rho_data      # velocity potential
        V_kappa = 1j * self.omega * kappa_data   # pressure potential

        # =====================================================================
        # 2. POTENTIALS (no S-scaling needed)
        # =====================================================================
        # enclosing_circle() is called separately for velocity and pressure,
        # so pre-normalisation (S-scaling) is not required.
        Vt_v = V_rho    # velocity potential
        Vt_p = V_kappa  # pressure potential

        # =====================================================================
        # 3. PER-COMPONENT CENTER & SCALE 
        # =====================================================================
        # Find enclosing circle for velocity and pressure components separately
        factory = rho.factory()

        center_v, radius_v = factory(Vt_v.ravel()).enclosing_circle()
        center_p, radius_p = factory(Vt_p.ravel()).enclosing_circle()

        # Clamp near-zero radius (homogeneous medium)
        radius_v = max(radius_v, abs(center_v) * 1e-6, 1e-30)
        radius_p = max(radius_p, abs(center_p) * 1e-6, 1e-30)

        # Per-component TT scaling (to achieve ||V_component|| = V_max)
        TT_v = V_max / radius_v
        TT_p = V_max / radius_p

        # Center-scaled potentials: V_cs = TT * (Vt - center)
        V_cs_v = TT_v * (Vt_v - center_v)
        V_cs_p = TT_p * (Vt_p - center_p)

        # B_scat = 1 - V_cs  (per component)
        B_scat_data = np.empty(vector_shape, dtype=np.complex128)
        B_scat_data[0] = 1.0 - V_cs_v
        B_scat_data[1] = 1.0 - V_cs_v
        B_scat_data[2] = 1.0 - V_cs_v
        B_scat_data[3] = 1.0 - V_cs_p
        self.B_scat = factory(B_scat_data)

        # =====================================================================
        # 4. PROPAGATOR COEFFICIENTS
        # =====================================================================
        # Tl = Tr = sqrt(TT),  V0 = center
        tl_v = np.sqrt(TT_v)
        tr_v = tl_v
        tl_p = np.sqrt(TT_p)
        tr_p = tl_p
        v0_v = center_v
        v0_p = center_p

        # Expose Tr factors for output un-scaling (u_physical = Tr * x_solver)
        self.tr_v = complex(tr_v)
        self.tr_p = complex(tr_p)

        # Kernel coefficients
        self.alpha = complex(tl_v * v0_v * tr_v + 1.0)  # velocity diagonal
        self.beta  = complex(tl_p * v0_p * tr_p + 1.0)  # pressure diagonal
        self.s_k   = complex(tl_v * tr_p)                # v-p coupling

        # The overall "scale" for the iteration framework.
        self.scale = complex(-1j * np.sqrt(TT_v * TT_p))
        # =====================================================================
        # 5. K-SPACE COORDINATES
        # =====================================================================
        kernels = []
        for d in range(self.ndim):
            kernel = self.coordinates_f(d)
            kernels.append(new_like(rho, kernel))
        self.kernels = tuple(kernels)

    def propagator(self, x: Array, /, *, out: Array):
        if not x.is_full:
            copy(x, out=out)
            x = out
        axes = tuple(range(1, self.ndim + 1))
        fft(x, axes=axes, out=out)
        acoustic_kernel(out, *self.kernels, self.alpha, self.beta, self.s_k, out=out)
        ifft(out, axes=axes, out=out)

    def inverse_propagator(self, x: Array, /, *, out: Array):
        if not x.is_full:
            copy(x, out=out)
            x = out
        axes = tuple(range(1, self.ndim + 1))
        fft(x, axes=axes, out=out)
        inverse_acoustic_kernel(out, *self.kernels, self.alpha, self.beta, self.s_k, out=out)
        ifft(out, axes=axes, out=out)

    def medium(self, x: Array, /, *, out: Array):
        multiply(x, self.B_scat, out=out)


# =========================================================================
#  KERNEL DISPATCHERS
# =========================================================================

@dispatch
def acoustic_kernel(
    x: NumpyArray, k_x: NumpyArray, k_y: NumpyArray, k_z: NumpyArray,
    alpha: complex, beta: complex, s_k: complex, /, *, out: NumpyArray
):
    _numba_acoustic_kernel(x.d, k_x.d, k_y.d, k_z.d, alpha, beta, s_k, out.d)


if _CUPY_AVAILABLE:
    @dispatch
    def acoustic_kernel(
        x: CupyArray, k_x: CupyArray, k_y: CupyArray, k_z: CupyArray,
        alpha: complex, beta: complex, s_k: complex, /, *, out: CupyArray
    ):
        _cupy_acoustic_kernel(
            x.d[0], x.d[1], x.d[2], x.d[3],
            k_x.d, k_y.d, k_z.d, alpha, beta, s_k,
            out.d[0], out.d[1], out.d[2], out.d[3],
        )


@dispatch
def inverse_acoustic_kernel(
    x: NumpyArray, k_x: NumpyArray, k_y: NumpyArray, k_z: NumpyArray,
    alpha: complex, beta: complex, s_k: complex, /, *, out: NumpyArray
):
    _numba_inverse_acoustic_kernel(x.d, k_x.d, k_y.d, k_z.d, alpha, beta, s_k, out.d)


if _CUPY_AVAILABLE:
    @dispatch
    def inverse_acoustic_kernel(
        x: CupyArray, k_x: CupyArray, k_y: CupyArray, k_z: CupyArray,
        alpha: complex, beta: complex, s_k: complex, /, *, out: CupyArray
    ):
        _cupy_inverse_acoustic_kernel(
            x.d[0], x.d[1], x.d[2], x.d[3],
            k_x.d, k_y.d, k_z.d, alpha, beta, s_k,
            out.d[0], out.d[1], out.d[2], out.d[3],
        )


# =========================================================================
#  NUMBA KERNELS
# =========================================================================
# Matches MATLAB propagator_kernel_inplace exactly:
#
#   K  = s_k · k                    (scaled wavevector)
#   K² = Kx² + Ky² + Kz²
#   μ⁻¹ = 1 / (K² + α·β)          (Schur complement denominator)
#
#   p_out = μ⁻¹ · (α·p - i·K·v)   (pressure from Schur complement)
#   v_out = (1/α) · (v - i·K·p_out)(velocity from back-substitution)
# =========================================================================

@numba.njit
def _numba_acoustic_kernel(x, k_x, k_y, k_z, alpha, beta, s_k, out):
    # Scaled wavevector
    Kx = s_k * k_x
    Ky = s_k * k_y
    Kz = s_k * k_z

    # Divergence and |K|²
    K_dot_v = Kx * x[0] + Ky * x[1] + Kz * x[2]
    K2 = Kx * Kx + Ky * Ky + Kz * Kz

    # Schur complement
    inv_mu = 1.0 / (K2 + alpha * beta)
    p_out = inv_mu * (alpha * x[3] - 1j * K_dot_v)

    # Back-substitute velocity
    inv_alpha = 1.0 / alpha
    out[0] = inv_alpha * (x[0] - 1j * Kx * p_out)
    out[1] = inv_alpha * (x[1] - 1j * Ky * p_out)
    out[2] = inv_alpha * (x[2] - 1j * Kz * p_out)
    out[3] = p_out


@numba.njit
def _numba_inverse_acoustic_kernel(x, k_x, k_y, k_z, alpha, beta, s_k, out):
    """Forward operator (L+1)x for testing/residuals."""
    Kx = s_k * k_x
    Ky = s_k * k_y
    Kz = s_k * k_z

    K_dot_v = Kx * x[0] + Ky * x[1] + Kz * x[2]

    out[0] = alpha * x[0] + 1j * Kx * x[3]
    out[1] = alpha * x[1] + 1j * Ky * x[3]
    out[2] = alpha * x[2] + 1j * Kz * x[3]
    out[3] = 1j * K_dot_v + beta * x[3]


# =========================================================================
#  CUPY KERNELS — only defined when CuPy is available
# =========================================================================

if _CUPY_AVAILABLE:
    @cupy.fuse
    def _cupy_acoustic_kernel(
        vx, vy, vz, p, k_x, k_y, k_z, alpha, beta, s_k,
        out_vx, out_vy, out_vz, out_p,
    ):
        Kx = s_k * k_x
        Ky = s_k * k_y
        Kz = s_k * k_z
        K_dot_v = Kx * vx + Ky * vy + Kz * vz
        K2 = Kx * Kx + Ky * Ky + Kz * Kz
        inv_mu = 1.0 / (K2 + alpha * beta)
        p_out = inv_mu * (alpha * p - 1j * K_dot_v)
        inv_alpha = 1.0 / alpha
        out_vx[:] = inv_alpha * (vx - 1j * Kx * p_out)
        out_vy[:] = inv_alpha * (vy - 1j * Ky * p_out)
        out_vz[:] = inv_alpha * (vz - 1j * Kz * p_out)
        out_p[:] = p_out

    @cupy.fuse
    def _cupy_inverse_acoustic_kernel(
        vx, vy, vz, p, k_x, k_y, k_z, alpha, beta, s_k,
        out_vx, out_vy, out_vz, out_p,
    ):
        Kx = s_k * k_x
        Ky = s_k * k_y
        Kz = s_k * k_z
        K_dot_v = Kx * vx + Ky * vy + Kz * vz
        out_vx[:] = alpha * vx + 1j * Kx * p
        out_vy[:] = alpha * vy + 1j * Ky * p
        out_vz[:] = alpha * vz + 1j * Kz * p
        out_p[:] = 1j * K_dot_v + beta * p
