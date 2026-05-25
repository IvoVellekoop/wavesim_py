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
    empty_like,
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

    Args:
        staggered: If True (default), velocity fields are evaluated on a
            staggered grid shifted by half a pixel relative to the pressure
            grid.  This preserves the skew-Hermitian structure of the
            differential operators and generally gives better convergence.
            If False, the original collocated grid is used.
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
        staggered: bool = True,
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
        self.staggered = staggered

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

        # =====================================================================
        # 2. Staggered density (per velocity component)
        # =====================================================================
        # When staggered, each velocity component d sees rho averaged between
        # the collocated point and its neighbour along axis d:
        #   rho_stag_d = 0.5 * (rho[i] + rho[i+1])
        # When not staggered, all components use the original rho.
        factory = rho.factory()

        if staggered:
            rho_stag = []
            for d in range(self.ndim):
                # Our FFT convention evaluates at +1/2 pixel, so we average with the NEXT neighbor
                rho_stag.append(0.5 * (rho_data + np.roll(rho_data, -1, axis=d)))
        else:
            rho_stag = [rho_data] * self.ndim

        # =====================================================================
        # 3. Per-component velocity potentials
        # =====================================================================
        # Each velocity dimension d has its own potential from staggered density
        V_rho = [1j * self.omega * rho_stag[d] for d in range(self.ndim)]
        V_kappa = 1j * self.omega * kappa_data   # pressure potential (unstaggered)

        # =====================================================================
        # 4. PER-COMPONENT CENTER & SCALE
        # =====================================================================
        # Velocity: pool all staggered potentials to find a single enclosing circle
        all_v_values = np.concatenate([V_rho[d].ravel() for d in range(self.ndim)])
        center_v, radius_v = factory(all_v_values).enclosing_circle()

        # Pressure: standard enclosing circle
        center_p, radius_p = factory(V_kappa.ravel()).enclosing_circle()

        # Clamp near-zero radius (homogeneous medium)
        radius_v = max(radius_v, abs(center_v) * 1e-6, 1e-30)
        radius_p = max(radius_p, abs(center_p) * 1e-6, 1e-30)

        # Per-component TT scaling (to achieve ||V_component|| = V_max)
        TT_v = V_max / radius_v
        TT_p = V_max / radius_p

        # Center-scaled potentials: V_cs = TT * (Vt - center)
        # Each velocity dimension d gets its own V_cs from its staggered density
        V_cs_v = [TT_v * (V_rho[d] - center_v) for d in range(self.ndim)]
        V_cs_p = TT_p * (V_kappa - center_p)

        # Allocate pressure scattering potential using factory
        self.B_p = factory((1.0 - V_cs_p).astype(rho_data.dtype))

        # Allocate imaginary components of velocity scattering potential (real arrays)
        real_dtype = rho_data.real.dtype
        if staggered:
            self.B_v_imag = []
            for d in range(self.ndim):
                self.B_v_imag.append(factory((-V_cs_v[d].imag).astype(real_dtype)))
        else:
            b_v = factory((-V_cs_v[0].imag).astype(real_dtype))
            self.B_v_imag = [b_v] * self.ndim

        # =====================================================================
        # 5. PROPAGATOR COEFFICIENTS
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
        # 6. K-SPACE COORDINATES
        # =====================================================================
        kernels = []
        for d in range(self.ndim):
            kernel = self.coordinates_f(d)
            kernels.append(new_like(rho, kernel))
        self.kernels = tuple(kernels)

        # =====================================================================
        # 7. STAGGERED SHIFT OPERATORS (Fourier domain)
        # =====================================================================
        # S_d = exp(i * k_d * dx / 2)  — half-pixel shift in Fourier space
        # When staggered=False these are not used (separate kernel path).
        if staggered:
            shifts = []
            for d in range(self.ndim):
                S_d = self.stagger_shift_f(d)
                shifts.append(new_like(rho, S_d))
            self.shifts = tuple(shifts)

        # --- Memory test ---
        mem_p = self.B_p.d.nbytes
        mem_v = sum(b.d.nbytes for b in self.B_v_imag)
        if not staggered:
            mem_v = self.B_v_imag[0].d.nbytes

        current_mb = (mem_p + mem_v) / 1024**2
        old_mb = (4 * self.B_p.d.size * 16) / 1024**2
        
        print(f"Old Scattering Memory: {old_mb:.2f} MB")
        print(f"New Scattering Memory: {current_mb:.2f} MB")
        print(f"Memory Saved: {old_mb - current_mb:.2f} MB")

    # =====================================================================
    #  PROPAGATOR / INVERSE PROPAGATOR
    # =====================================================================
    def propagator(self, x: Array, /, *, out: Array):
        if not x.is_full:
            copy(x, out=out)
            x = out
        axes = tuple(range(1, self.ndim + 1))
        fft(x, axes=axes, out=out)
        if self.staggered:
            staggered_acoustic_kernel(
                out, *self.kernels, *self.shifts,
                self.alpha, self.beta, self.s_k, out=out,
            )
        else:
            acoustic_kernel(
                out, *self.kernels,
                self.alpha, self.beta, self.s_k, out=out,
            )
        ifft(out, axes=axes, out=out)

    def inverse_propagator(self, x: Array, /, *, out: Array):
        if not x.is_full:
            copy(x, out=out)
            x = out
        axes = tuple(range(1, self.ndim + 1))
        fft(x, axes=axes, out=out)
        if self.staggered:
            inverse_staggered_acoustic_kernel(
                out, *self.kernels, *self.shifts,
                self.alpha, self.beta, self.s_k, out=out,
            )
        else:
            inverse_acoustic_kernel(
                out, *self.kernels,
                self.alpha, self.beta, self.s_k, out=out,
            )
        ifft(out, axes=axes, out=out)

    def medium(self, x: Array, /, *, out: Array):
        if not x.is_full:
            copy(x, out=out)
            x = out
        acoustic_medium_kernel(
            x, self.B_v_imag[0], self.B_v_imag[1], self.B_v_imag[2], self.B_p, out=out
        )


# =========================================================================
#  COLLOCATED KERNEL DISPATCHERS  (staggered=False)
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
#  STAGGERED KERNEL DISPATCHERS  (staggered=True)
# =========================================================================

@dispatch
def staggered_acoustic_kernel(
    x: NumpyArray,
    k_x: NumpyArray, k_y: NumpyArray, k_z: NumpyArray,
    s_x: NumpyArray, s_y: NumpyArray, s_z: NumpyArray,
    alpha: complex, beta: complex, s_k: complex, /, *, out: NumpyArray
):
    _numba_staggered_acoustic_kernel(
        x.d, k_x.d, k_y.d, k_z.d, s_x.d, s_y.d, s_z.d,
        alpha, beta, s_k, out.d,
    )


if _CUPY_AVAILABLE:
    @dispatch
    def staggered_acoustic_kernel(
        x: CupyArray,
        k_x: CupyArray, k_y: CupyArray, k_z: CupyArray,
        s_x: CupyArray, s_y: CupyArray, s_z: CupyArray,
        alpha: complex, beta: complex, s_k: complex, /, *, out: CupyArray
    ):
        _cupy_staggered_acoustic_kernel(
            x.d[0], x.d[1], x.d[2], x.d[3],
            k_x.d, k_y.d, k_z.d, s_x.d, s_y.d, s_z.d,
            alpha, beta, s_k,
            out.d[0], out.d[1], out.d[2], out.d[3],
        )


@dispatch
def inverse_staggered_acoustic_kernel(
    x: NumpyArray,
    k_x: NumpyArray, k_y: NumpyArray, k_z: NumpyArray,
    s_x: NumpyArray, s_y: NumpyArray, s_z: NumpyArray,
    alpha: complex, beta: complex, s_k: complex, /, *, out: NumpyArray
):
    _numba_inverse_staggered_acoustic_kernel(
        x.d, k_x.d, k_y.d, k_z.d, s_x.d, s_y.d, s_z.d,
        alpha, beta, s_k, out.d,
    )


if _CUPY_AVAILABLE:
    @dispatch
    def inverse_staggered_acoustic_kernel(
        x: CupyArray,
        k_x: CupyArray, k_y: CupyArray, k_z: CupyArray,
        s_x: CupyArray, s_y: CupyArray, s_z: CupyArray,
        alpha: complex, beta: complex, s_k: complex, /, *, out: CupyArray
    ):
        _cupy_inverse_staggered_acoustic_kernel(
            x.d[0], x.d[1], x.d[2], x.d[3],
            k_x.d, k_y.d, k_z.d, s_x.d, s_y.d, s_z.d,
            alpha, beta, s_k,
            out.d[0], out.d[1], out.d[2], out.d[3],
        )


# =========================================================================
#  COLLOCATED NUMBA KERNELS  (staggered=False)
# =========================================================================
# Schur complement form:
#   K  = s_k * k                    (scaled wavevector)
#   K2 = Kx**2 + Ky**2 + Kz**2
#   mu_inv = 1 / (K2 + alpha*beta)  (Schur complement denominator)
#
#   p_out = mu_inv * (alpha*p - i*K.v)   (pressure from Schur complement)
#   v_out = (1/alpha) * (v - i*K*p_out)  (velocity from back-substitution)
# =========================================================================

@numba.njit
def _numba_acoustic_kernel(x, k_x, k_y, k_z, alpha, beta, s_k, out):
    # Scaled wavevector
    Kx = s_k * k_x
    Ky = s_k * k_y
    Kz = s_k * k_z

    # Divergence and |K|^2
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
#  STAGGERED NUMBA KERNELS  (staggered=True)
# =========================================================================
# Staggered Schur complement — identical structure to collocated, but the
# wavenumber components are modified by the half-grid shift operators:
#
#   Divergence (p <- v):  k_d * conj(S_d)   (backward shift)
#   Gradient   (v <- p):  k_d * S_d          (forward shift)
#
# |K|^2 is unchanged because |S_d|^2 = 1 for real k_d and real dx.
# =========================================================================

@numba.njit
def _numba_staggered_acoustic_kernel(x, k_x, k_y, k_z, s_x, s_y, s_z,
                                     alpha, beta, s_k, out):
    # Gradient wavevectors (forward shift, used for v <- p back-substitution)
    Kx_grad = s_k * k_x * s_x
    Ky_grad = s_k * k_y * s_y
    Kz_grad = s_k * k_z * s_z

    # Divergence wavevectors (backward shift, used for p <- v)
    Kx_div = s_k * k_x * np.conj(s_x)
    Ky_div = s_k * k_y * np.conj(s_y)
    Kz_div = s_k * k_z * np.conj(s_z)

    # Divergence: K_dot_v uses backward-shifted wavenumbers
    K_dot_v = Kx_div * x[0] + Ky_div * x[1] + Kz_div * x[2]

    # |K|^2 is the same as collocated (|S_d|^2 = 1)
    Kx_bare = s_k * k_x
    Ky_bare = s_k * k_y
    Kz_bare = s_k * k_z
    K2 = Kx_bare * Kx_bare + Ky_bare * Ky_bare + Kz_bare * Kz_bare

    # Schur complement (same denominator as collocated)
    inv_mu = 1.0 / (K2 + alpha * beta)
    p_out = inv_mu * (alpha * x[3] - 1j * K_dot_v)

    # Back-substitute velocity using forward-shifted wavenumbers
    inv_alpha = 1.0 / alpha
    out[0] = inv_alpha * (x[0] - 1j * Kx_grad * p_out)
    out[1] = inv_alpha * (x[1] - 1j * Ky_grad * p_out)
    out[2] = inv_alpha * (x[2] - 1j * Kz_grad * p_out)
    out[3] = p_out


@numba.njit
def _numba_inverse_staggered_acoustic_kernel(x, k_x, k_y, k_z, s_x, s_y, s_z,
                                             alpha, beta, s_k, out):
    """Forward staggered operator (L+1)x for testing/residuals."""
    # Gradient (forward shift)
    Kx_grad = s_k * k_x * s_x
    Ky_grad = s_k * k_y * s_y
    Kz_grad = s_k * k_z * s_z

    # Divergence (backward shift)
    Kx_div = s_k * k_x * np.conj(s_x)
    Ky_div = s_k * k_y * np.conj(s_y)
    Kz_div = s_k * k_z * np.conj(s_z)

    K_dot_v = Kx_div * x[0] + Ky_div * x[1] + Kz_div * x[2]

    out[0] = alpha * x[0] + 1j * Kx_grad * x[3]
    out[1] = alpha * x[1] + 1j * Ky_grad * x[3]
    out[2] = alpha * x[2] + 1j * Kz_grad * x[3]
    out[3] = 1j * K_dot_v + beta * x[3]


# =========================================================================
#  CUPY KERNELS — only defined when CuPy is available
# =========================================================================

if _CUPY_AVAILABLE:
    # --- Collocated CuPy kernels ---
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

    # --- Staggered CuPy kernels ---
    @cupy.fuse
    def _cupy_staggered_acoustic_kernel(
        vx, vy, vz, p, k_x, k_y, k_z, s_x, s_y, s_z,
        alpha, beta, s_k,
        out_vx, out_vy, out_vz, out_p,
    ):
        # Gradient (forward shift)
        Kx_grad = s_k * k_x * s_x
        Ky_grad = s_k * k_y * s_y
        Kz_grad = s_k * k_z * s_z
        # Divergence (backward shift)
        Kx_div = s_k * k_x * cupy.conj(s_x)
        Ky_div = s_k * k_y * cupy.conj(s_y)
        Kz_div = s_k * k_z * cupy.conj(s_z)
        # Divergence
        K_dot_v = Kx_div * vx + Ky_div * vy + Kz_div * vz
        # |K|^2 (unshifted, |S|^2=1)
        Kx_bare = s_k * k_x
        Ky_bare = s_k * k_y
        Kz_bare = s_k * k_z
        K2 = Kx_bare * Kx_bare + Ky_bare * Ky_bare + Kz_bare * Kz_bare
        # Schur complement
        inv_mu = 1.0 / (K2 + alpha * beta)
        p_out = inv_mu * (alpha * p - 1j * K_dot_v)
        # Back-substitute with gradient shift
        inv_alpha = 1.0 / alpha
        out_vx[:] = inv_alpha * (vx - 1j * Kx_grad * p_out)
        out_vy[:] = inv_alpha * (vy - 1j * Ky_grad * p_out)
        out_vz[:] = inv_alpha * (vz - 1j * Kz_grad * p_out)
        out_p[:] = p_out

    @cupy.fuse
    def _cupy_inverse_staggered_acoustic_kernel(
        vx, vy, vz, p, k_x, k_y, k_z, s_x, s_y, s_z,
        alpha, beta, s_k,
        out_vx, out_vy, out_vz, out_p,
    ):
        Kx_grad = s_k * k_x * s_x
        Ky_grad = s_k * k_y * s_y
        Kz_grad = s_k * k_z * s_z
        Kx_div = s_k * k_x * cupy.conj(s_x)
        Ky_div = s_k * k_y * cupy.conj(s_y)
        Kz_div = s_k * k_z * cupy.conj(s_z)
        K_dot_v = Kx_div * vx + Ky_div * vy + Kz_div * vz
        out_vx[:] = alpha * vx + 1j * Kx_grad * p
        out_vy[:] = alpha * vy + 1j * Ky_grad * p
        out_vz[:] = alpha * vz + 1j * Kz_grad * p
        out_p[:] = 1j * K_dot_v + beta * p


# =========================================================================
#  MEDIUM KERNELS
# =========================================================================

@dispatch
def acoustic_medium_kernel(
    x: NumpyArray, b_vx: NumpyArray, b_vy: NumpyArray, b_vz: NumpyArray, b_p: NumpyArray, /, *, out: NumpyArray
):
    _numba_medium_kernel(x.d, b_vx.d, b_vy.d, b_vz.d, b_p.d, out.d)


if _CUPY_AVAILABLE:
    @dispatch
    def acoustic_medium_kernel(
        x: CupyArray, b_vx: CupyArray, b_vy: CupyArray, b_vz: CupyArray, b_p: CupyArray, /, *, out: CupyArray
    ):
        _cupy_medium_kernel(
            x.d[0], x.d[1], x.d[2], x.d[3], b_vx.d, b_vy.d, b_vz.d, b_p.d,
            out.d[0], out.d[1], out.d[2], out.d[3]
        )


@numba.njit
def _numba_medium_kernel(x, b_vx, b_vy, b_vz, b_p, out):
    out[0] = x[0] * (1.0 + 1j * b_vx)
    out[1] = x[1] * (1.0 + 1j * b_vy)
    out[2] = x[2] * (1.0 + 1j * b_vz)
    out[3] = x[3] * b_p


if _CUPY_AVAILABLE:
    @cupy.fuse
    def _cupy_medium_kernel(vx, vy, vz, p, b_vx, b_vy, b_vz, b_p, out_vx, out_vy, out_vz, out_p):
        out_vx[:] = vx * (1.0 + 1j * b_vx)
        out_vy[:] = vy * (1.0 + 1j * b_vy)
        out_vz[:] = vz * (1.0 + 1j * b_vz)
        out_p[:]  = p * b_p
