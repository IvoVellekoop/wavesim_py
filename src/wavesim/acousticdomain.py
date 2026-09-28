from typing import Callable
from numpy.typing import NDArray
import numpy as np
import numba

# todo: re-introduce CUPY_AVAILABLE check
import cupy

from wavesim.engine import (
    NumpyArray,
    NumpyBackend,
    Array,
    CupyArray,
    CupyBackend,
    Medium,
    copy,
)
from wavesim.domain import Domain


def compute_acoustic_potential(
    c: NDArray[np.floating] | NumpyArray,
    rho: NDArray[np.floating] | NumpyArray,
    a: NDArray[np.floating] | NumpyArray,
    frequency: float,
) -> NDArray[np.complex64 | np.complex128]:
    """
    Computes the complex acoustic scattering potential from the sound speed, density, and absorption coefficient.

    Args:
        c: Sound speed (m/s) array.
        rho: Density (kg/m^3) array.
        a: Absorption coefficient (1/m) array.
        frequency: Frequency (Hz).

    Returns:
        numpy array with shape [...c.shape, 2], containing columns [κ, ρ] with κ the compressibility (complex, incorporating absorption) and ρ the density (real)
    """
    result = np.empty(c.shape + (2,), dtype=(np.complex128 if c.dtype == np.float64 else np.complex64))
    omega = 2.0 * np.pi * frequency
    c = c.d if isinstance(c, NumpyArray) else c  # type: ignore
    rho = rho.d if isinstance(rho, NumpyArray) else rho  # type: ignore
    a = a.d if isinstance(a, NumpyArray) else a  # type: ignore
    return _compute_acoustic_potential(c, rho, a, omega, out=result)


@numba.njit(fastmath=True, cache=True)
def _compute_acoustic_potential(c, rho, a, omega, out):
    # convert the sound speed squared to a complex number to incorporate absorption
    # this function is implemented with numba.njit to prevent allocation of intermediate arrays
    delta = 2.0 * a * c / omega
    c2_complex = c**2 / (1.0 + 1j * delta)
    # use c²=1/(ρκ), this incorporates the absorption as imaginary component of κ
    kappa = 1 / (rho * c2_complex)
    out[..., 0] = kappa
    out[..., 1] = rho
    return out


class Acoustic(Domain):
    """
    Time-harmonic acoustic wave equation for inhomogeneous media.

    Solves a 4-component system coupling velocity (vx, vy, vz) and pressure (p).

    The state vector is x = (vx, vy, vz, p).

    Args:
        medium: Medium object of 'acoustic' type. The medium has two components:
            - κ (complex) compressibility
            - ρ (real) mass density.
            (also see `compute_acoustic_potential`)
        frequency: The temporal frequency of the wave equation.
        pixel_size: The physical size of a single grid cell (pixel/voxel).
        periodic: A tuple of booleans indicating whether the domain is periodic
            along each dimension. Default is (True, True, True).
        V_max: Maximum allowed scattering potential magnitude, used for scaling.
            Default is 0.95.
        staggered: If True (default), velocity fields are evaluated on a
            staggered grid shifted by +1/2 pixel relative to the pressure
            grid. Specifically, the velocity component v_d is shifted forward
            by +1/2 pixel along dimension d. This preserves the skew-Hermitian
            structure of the differential operators and generally gives better
            convergence. If False, the original collocated grid is used.
            Use `wavesim.utilities.get_staggered_coordinates(shape, pixel_size, dim)`
            to retrieve the correct physical coordinates for plotting or
            interpolating velocity components.
    """

    _kernel: Callable[[NumpyArray | CupyArray, NumpyArray | CupyArray], None]
    _inverse_kernel: Callable[[NumpyArray | CupyArray, NumpyArray | CupyArray], None]
    pre_scale: Array
    post_scale: Array
    shift: Array  # todo: remove shift parameter?

    def __init__(
        self,
        *,
        medium: Medium,
        frequency: float,
        staggered: bool = True,
    ):
        if medium.type != "diagonal" or medium.element_shape != (2,):
            raise ValueError(
                f"Medium must be of type 'diagonal' with element shape (2,), got {medium.type} with element shape {medium.element_shape}"
            )
        if medium.blocked:
            raise ValueError("Blocked media are not supported.")

        # estimate wavelength. Use c²=1/(κρ)
        # todo: currently computes center wavelength
        # we could also do a worst-case estimate sqrt((center[0] - radius[0])/(center[1]+radius[1]))
        super().__init__(medium=medium, vector_shape=(4, *medium.full_shape))
        c_center = np.sqrt(1 / abs(medium.center[0] * medium.center[1]))  # c=sqrt(1/(κρ))
        self._medium.check_pixel_size(c_center / frequency)

        self.omega = float(2.0 * np.pi * frequency)
        self.frequency = float(frequency)
        self.staggered = bool(staggered)
        pre_scale, post_scale, shift = self._medium._scale(base_scale=-0.95j)  # type: ignore
        # `pre_scale` and `post_scale` from Medium._scale are purely internal: they set up the
        # enclosing-circle spectral conditioning of the scattering potential B.  They are used
        # below only to derive k_scale (the gradient/divergence coupling constant).
        #
        # For the iteration framework (iteration.py) we need T_l and T_r — the LEFT and RIGHT
        # physical preconditioning matrices that convert between physical fields and the scaled
        # internal variable.  Because T_l = T_r = diag(t_v, t_v, t_v, t_p) by symmetry:
        #
        #   t_v = sqrt(V_max / omega) * pre_scale[density]      [for vx, vy, vz]
        #   t_p = sqrt(V_max / omega) * pre_scale[kappa]        [for pressure]
        #
        # These are purely real (no imaginary component), so the solver returns physical fields
        # directly after applying post_scale — no manual phase correction is needed in user code.
        # See Source_Scaling.md Section 9.2 for the full derivation.
        V_max = abs(-0.95j)  # = 0.95, target spectral radius
        t_phys = float(np.sqrt(V_max / self.omega)) * pre_scale  # [t_kappa, t_rho], real-valued
        vdim = len(self.vector_shape)

        # pre_scale / source_scale: left preconditioner T_l applied to source in iteration.py
        # post_scale: right preconditioner T_r applied to convert output to physical units
        # Ordering: pre_scale[[1,1,1,0]] → [t_rho, t_rho, t_rho, t_kappa] = [t_v, t_v, t_v, t_p]
        self.pre_scale = self.backend.allocate(t_phys[[1, 1, 1, 0]], is_complex=False).roll_axis(1, ndim=vdim)
        self.source_scale = self.pre_scale
        self.post_scale = self.backend.allocate(t_phys[[1, 1, 1, 0]]).roll_axis(1, vdim)
        self.shift = self.backend.allocate(shift)
        # Physical transformation amplitudes (for documentation / future use)
        self.tr_v = complex(t_phys[1])   # velocity physical scale factor
        self.tr_p = complex(t_phys[0])   # pressure physical scale factor

        # Extract scaled medium coefficients (B = 1 - V)
        # self._medium.permittivity[..., 0] is B_kappa (compressibility)
        # self._medium.permittivity[..., 1] is B_rho (density)
        b_data = self._medium.permittivity.d
        self.B_p = b_data[..., 0]
        b_rho = b_data[..., 1]

        if self.staggered:
            roll_fn = np.roll if isinstance(medium.backend, NumpyBackend) else cupy.roll
            b_v = []
            for d in range(self.ndim):
                b_v.append(0.5 * (b_rho + roll_fn(b_rho, -1, axis=d)))
            while len(b_v) < 3:
                b_v.append(b_rho)
            self.B_v = tuple(b_v)
        else:
            self.B_v = (b_rho, b_rho, b_rho)

        # =====================================================================
        # K-SPACE COORDINATES
        # construct kernels for the velocity components and for the pressure component
        # pre_scale and post_scale have two components, corresponding to the scale factor for
        # the velocity components and for the pressure component.
        # the scales modify the initial problem as A → -pre_scale @ A @ post_scale
        # this means that the blocks with the k-space coordinates (the gradient operator) are scaled
        # with -pre_scale[0] * post_scale[1], and -pre_scale[1] * posts_scale[0]
        # Use the scale for the velocity component ([0]), and keep track of the relative scale of the pressure component ([-1])
        # the kernels are already rotated to the respective axes (in medim.coordinates_f), but we need to add
        # a single leading dimension to index the vector elements (pressure and velocity)
        # =====================================================================

        k_scale: float = -(-1.0j * pre_scale[0] * post_scale[1] / self.omega).real
        assert np.allclose(k_scale, -(-1.0j * pre_scale[1] * post_scale[0] / self.omega).real)

        beta: complex = shift[0]  # compressibility shift (applied to pressure component)
        alpha: complex = shift[1]  # density shift (applied to velocity components)

        if self.staggered:
            # OPTIMIZED: store only k_grad (3 arrays instead of 9).
            # k_div = conj(k_grad) and K² = |k_grad|² are computed on the fly in the kernels.
            k_grad = []
            for d in range(self.ndim):
                S_d = self.stagger_shift_f(d)
                k_d = k_scale * medium.coordinates_f(d)
                k_grad.append(self.backend.allocate(k_d * S_d).roll_axis(0, ndim=self.ndim))
            self.k_grad = tuple(k_grad)
            # self.kernels and self.k_div intentionally omitted -- saves 6 GPU arrays
        else:
            self.kernels = tuple(
                self.backend.allocate(k_scale * medium.coordinates_f(d)).roll_axis(0, ndim=self.ndim)
                for d in range(self.ndim)
            )

        if isinstance(medium.backend, NumpyBackend):
            if self.staggered:
                k_g_list = [k.d for k in self.k_grad]
                while len(k_g_list) < 3:
                    k_g_list.append(np.zeros_like(k_g_list[0]))
                kx_g, ky_g, kz_g = k_g_list[0], k_g_list[1], k_g_list[2]

                self._kernel = lambda x, out: _numba_staggered_acoustic_kernel(
                    x.d, kx_g, ky_g, kz_g, alpha, beta, x.d[0].size, out.d
                )
                self._inverse_kernel = lambda x, out: _numba_inverse_staggered_acoustic_kernel(
                    x.d, kx_g, ky_g, kz_g, alpha, beta, x.d[0].size, out.d
                )
            else:
                k_list = [k.d for k in self.kernels]
                while len(k_list) < 3:
                    k_list.append(np.zeros_like(k_list[0]))
                kx, ky, kz = k_list[0], k_list[1], k_list[2]

                self._kernel = lambda x, out: _numba_acoustic_kernel(
                    x.d, kx, ky, kz, alpha, beta, x.d[0].size, out.d
                )
                self._inverse_kernel = lambda x, out: _numba_inverse_acoustic_kernel(
                    x.d, kx, ky, kz, alpha, beta, x.d[0].size, out.d
                )
        elif isinstance(self.backend, CupyBackend):
            if self.staggered:
                k_g_list = [k.d for k in self.k_grad]
                while len(k_g_list) < 3:
                    k_g_list.append(cupy.zeros_like(k_g_list[0]))
                kx_g, ky_g, kz_g = k_g_list[0], k_g_list[1], k_g_list[2]

                self._kernel = lambda x, out: _cupy_staggered_acoustic_kernel(
                    x.d[0], x.d[1], x.d[2], x.d[3],
                    kx_g.real, kx_g.imag,
                    ky_g.real, ky_g.imag,
                    kz_g.real, kz_g.imag,
                    alpha, beta,
                    x.d[0].size,
                    out.d[0], out.d[1], out.d[2], out.d[3],
                )
                self._inverse_kernel = lambda x, out: _cupy_inverse_staggered_acoustic_kernel(
                    x.d[0], x.d[1], x.d[2], x.d[3],
                    kx_g.real, kx_g.imag,
                    ky_g.real, ky_g.imag,
                    kz_g.real, kz_g.imag,
                    alpha, beta,
                    x.d[0].size,
                    out.d[0], out.d[1], out.d[2], out.d[3],
                )
            else:
                k_list = [k.d for k in self.kernels]
                while len(k_list) < 3:
                    k_list.append(cupy.zeros_like(k_list[0]))
                kx, ky, kz = k_list[0], k_list[1], k_list[2]

                self._kernel = lambda x, out: _cupy_acoustic_kernel(
                    x.d[0], x.d[1], x.d[2], x.d[3],
                    kx, ky, kz,
                    alpha, beta,
                    x.d[0].size,
                    out.d[0], out.d[1], out.d[2], out.d[3]
                )
                self._inverse_kernel = lambda x, out: _cupy_inverse_acoustic_kernel(
                    x.d[0], x.d[1], x.d[2], x.d[3],
                    kx, ky, kz,
                    alpha, beta,
                    x.d[0].size,
                    out.d[0], out.d[1], out.d[2], out.d[3]
                )

    def medium(self, x: Array, /, *, out: Array):
        if not x.is_full:
            copy(out, x)
            x = out
        if isinstance(x, NumpyArray):
            _numba_medium_kernel(x.d, self.B_v[0], self.B_v[1], self.B_v[2], self.B_p, out.d)  # type: ignore
        elif isinstance(x, CupyArray):
            _cupy_medium_kernel(x.d, self.B_v[0], self.B_v[1], self.B_v[2], self.B_p, out.d)  # type: ignore
        else:
            raise ValueError(f"Unsupported array type {type(x)}")


@numba.njit(cache=True, fastmath=True)
def _numba_medium_kernel(x, b_vx, b_vy, b_vz, b_p, out):
    out[0] = x[0] * b_vx
    out[1] = x[1] * b_vy
    out[2] = x[2] * b_vz
    out[3] = x[3] * b_p


def _cupy_medium_kernel(x, b_vx, b_vy, b_vz, b_p, out):
    out[0] = x[0] * b_vx
    out[1] = x[1] * b_vy
    out[2] = x[2] * b_vz
    out[3] = x[3] * b_p


# =========================================================================
#  FOURIER SPACE KERNELS
# =========================================================================
# Note on numel: Domain.propagator uses out.ifft("forward"), which skips the
# 1/N normalization in the inverse FFT. Dividing by `numel` (spatial grid size)
# inside these kernels applies that normalization.

# =========================================================================
#  COLLOCATED NUMBA KERNELS  (staggered=False)
# =========================================================================
# Derivation using Sherman-Morrison
# Schur complement form:
#   K  = s_k * k                    (scaled wavevector)
#   K2 = Kx**2 + Ky**2 + Kz**2
#   mu_inv = 1 / (K2 + alpha*beta)  (Schur complement denominator)
#
#   p_out = mu_inv * (alpha*p - i*K·v)   (pressure from Schur complement) [check sign of K·v term]
#   v_out = (1/alpha) * (v - i*K*p_out)  (velocity from back-substitution)
# =========================================================================
@numba.njit(cache=True, fastmath=True)
def _numba_acoustic_kernel(x, k_x, k_y, k_z, alpha, beta, numel, out):
    # Divergence and |K|^2
    K_dot_v = k_x * x[0] + k_y * x[1] + k_z * x[2]  # K·v
    K2 = k_x * k_x + k_y * k_y + k_z * k_z  # K·k

    # Schur complement (scaled by α)
    p_out = (alpha * x[3] - 1j * K_dot_v) / (K2 + alpha * beta)

    # Back-substitute velocity
    inv_alpha = 1.0 / alpha
    inv_numel = 1.0 / numel
    out[0] = inv_alpha * (x[0] - 1j * k_x * p_out) * inv_numel
    out[1] = inv_alpha * (x[1] - 1j * k_y * p_out) * inv_numel
    out[2] = inv_alpha * (x[2] - 1j * k_z * p_out) * inv_numel
    out[3] = p_out * inv_numel


@numba.njit(cache=True, fastmath=True)
def _numba_inverse_acoustic_kernel(x, k_x, k_y, k_z, alpha, beta, numel, out):
    """Forward operator (L+1)x for testing/residuals."""
    K_dot_v = k_x * x[0] + k_y * x[1] + k_z * x[2]

    inv_numel = 1.0 / numel
    out[0] = (alpha * x[0] + 1j * k_x * x[3]) * inv_numel
    out[1] = (alpha * x[1] + 1j * k_y * x[3]) * inv_numel
    out[2] = (alpha * x[2] + 1j * k_z * x[3]) * inv_numel
    out[3] = (1j * K_dot_v + beta * x[3]) * inv_numel


# =========================================================================
#  STAGGERED NUMBA KERNELS  (staggered=True, memory-optimized)
# =========================================================================
# Only k_grad is stored.  Identities used:
#   K²      = |kx_grad|² + |ky_grad|² + |kz_grad|²   (since |S_d| = 1)
#   k_div_d = conj(k_grad_d)                           (since k_d is real)
# This saves 6 full-sized arrays compared to the non-optimized version.
# =========================================================================


@numba.njit(cache=True, fastmath=True)
def _numba_staggered_acoustic_kernel(x, kx_grad, ky_grad, kz_grad, alpha, beta, numel, out):
    """Optimised staggered propagator -- only k_grad, no k_div or kernels."""
    # K² from |k_grad_d|² -- no separate k_x/k_y/k_z arrays needed
    K2 = (kx_grad.real**2 + kx_grad.imag**2
        + ky_grad.real**2 + ky_grad.imag**2
        + kz_grad.real**2 + kz_grad.imag**2)

    # Divergence (v -> p): k_div = conj(k_grad)
    K_dot_v = (np.conj(kx_grad) * x[0]
             + np.conj(ky_grad) * x[1]
             + np.conj(kz_grad) * x[2])

    # Schur complement
    inv_mu = 1.0 / (K2 + alpha * beta)
    p_out = inv_mu * (alpha * x[3] - 1j * K_dot_v)

    # Back-substitute velocity (v <- p): gradient uses k_grad
    inv_alpha = 1.0 / alpha
    inv_numel = 1.0 / numel
    out[0] = inv_alpha * (x[0] - 1j * kx_grad * p_out) * inv_numel
    out[1] = inv_alpha * (x[1] - 1j * ky_grad * p_out) * inv_numel
    out[2] = inv_alpha * (x[2] - 1j * kz_grad * p_out) * inv_numel
    out[3] = p_out * inv_numel


@numba.njit(cache=True, fastmath=True)
def _numba_inverse_staggered_acoustic_kernel(x, kx_grad, ky_grad, kz_grad, alpha, beta, numel, out):
    """Forward staggered operator (L+1)x -- optimised version."""
    # Divergence: k_div = conj(k_grad)
    K_dot_v = (np.conj(kx_grad) * x[0]
             + np.conj(ky_grad) * x[1]
             + np.conj(kz_grad) * x[2])

    inv_numel = 1.0 / numel
    out[0] = (alpha * x[0] + 1j * kx_grad * x[3]) * inv_numel
    out[1] = (alpha * x[1] + 1j * ky_grad * x[3]) * inv_numel
    out[2] = (alpha * x[2] + 1j * kz_grad * x[3]) * inv_numel
    out[3] = (1j * K_dot_v + beta * x[3]) * inv_numel


# =========================================================================
#  CUPY KERNELS — only defined when CuPy is available
# =========================================================================


# --- Collocated CuPy kernels ---
# todo: convert to real kernel, because fuse does not work with in place modification (x=out)
@cupy.fuse
def _cupy_acoustic_kernel(x_x, x_y, x_z, x_p, k_x, k_y, k_z, alpha, beta, numel, out_x, out_y, out_z, out_p):
    # reference implementation: non-accretivity = -0.02807660400867462
    # K_dot_v = k_x * x_x + k_y * x_y + k_z * x_z
    # K2 = k_x * k_x + k_y * k_y + k_z * k_z
    # inv_mu = 1.0 / (K2 + alpha * beta)
    # p_out = inv_mu * (alpha * x_p - 1j * K_dot_v)
    # inv_alpha = 1.0 / alpha
    # out_x[:] = inv_alpha * (x_x - 1j * k_x * p_out)
    # out_y[:] = inv_alpha * (x_y - 1j * k_y * p_out)
    # out_z[:] = inv_alpha * (x_z - 1j * k_z * p_out)
    # out_p[:] = p_out

    # works! non-accretivity < 1e-6
    # does cupy use fast approximate reciprocal??
    K_dot_v = k_x * x_x + k_y * x_y + k_z * x_z
    K2 = k_x * k_x + k_y * k_y + k_z * k_z
    p_out = (alpha * x_p - 1j * K_dot_v) / (K2 + alpha * beta)
    inv_alpha = 1.0 / alpha
    out_x[:] = inv_alpha * (x_x - 1j * k_x * p_out) / numel
    out_y[:] = inv_alpha * (x_y - 1j * k_y * p_out) / numel
    out_z[:] = inv_alpha * (x_z - 1j * k_z * p_out) / numel
    out_p[:] = p_out / numel

    # non-accretivity: -0.1237570196390152 (worse)
    # K_dot_v = k_x * x_x + k_y * x_y + k_z * x_z
    # K2 = k_x * k_x + k_y * k_y + k_z * k_z
    # inv_alpha = 1.0 / alpha
    # inv_mu = 1.0 / (K2 + alpha * beta)
    # p_out_a = inv_mu * (x_p - 1j * K_dot_v * inv_alpha)
    # out_x[:] = inv_alpha * x_x - 1j * k_x * p_out_a
    # out_y[:] = inv_alpha * x_y - 1j * k_y * p_out_a
    # out_z[:] = inv_alpha * x_z - 1j * k_z * p_out_a
    # out_p[:] = inv_alpha * p_out_a

    # non-accretivity: -0.11705787479877472
    # inv_alpha = 1.0 / alpha
    # K_dot_v = inv_alpha * (k_x * x_x + k_y * x_y + k_z * x_z)
    # K2 = inv_alpha * (k_x * k_x + k_y * k_y + k_z * k_z)
    # inv_mu_a = 1.0 / (K2 + beta)  # inv_mu · alpha
    # p_out = inv_mu_a * (x_p - 1j * K_dot_v)
    # out_x[:] = inv_alpha * (x_x - 1j * k_x * p_out)
    # out_y[:] = inv_alpha * (x_y - 1j * k_y * p_out)
    # out_z[:] = inv_alpha * (x_z - 1j * k_z * p_out)
    # out_p[:] = p_out


@cupy.fuse
def _cupy_inverse_acoustic_kernel(x_x, x_y, x_z, x_p, k_x, k_y, k_z, alpha, beta, numel, out_x, out_y, out_z, out_p):
    K_dot_v = k_x * x_x + k_y * x_y + k_z * x_z
    out_x[:] = (alpha * x_x + 1j * k_x * x_p) / numel
    out_y[:] = (alpha * x_y + 1j * k_y * x_p) / numel
    out_z[:] = (alpha * x_z + 1j * k_z * x_p) / numel
    out_p[:] = (1j * K_dot_v + beta * x_p) / numel


# --- Staggered CuPy kernels (memory-optimized) ---
# Only k_grad is stored (as real/imag pairs).  Identities used:
#   K²      = |kx_grad|² + |ky_grad|² + |kz_grad|²   (since |S_d| = 1)
#   k_div_d = conj(k_grad_d)                           (since k_d is real)
@cupy.fuse
def _cupy_staggered_acoustic_kernel(
    x_x, x_y, x_z, x_p,
    kx_r, kx_i,
    ky_r, ky_i,
    kz_r, kz_i,
    alpha, beta, numel,
    out_x, out_y, out_z, out_p,
):
    # K² from |k_grad_d|²
    K2 = (kx_r * kx_r + kx_i * kx_i
        + ky_r * ky_r + ky_i * ky_i
        + kz_r * kz_r + kz_i * kz_i)
    # Divergence: k_div = conj(k_grad) = k_r - 1j*k_i
    K_dot_v = ((kx_r - 1j * kx_i) * x_x
             + (ky_r - 1j * ky_i) * x_y
             + (kz_r - 1j * kz_i) * x_z)
    # Schur complement
    p_out = (alpha * x_p - 1j * K_dot_v) / (K2 + alpha * beta)
    # Back-substitute: gradient uses k_grad = k_r + 1j*k_i
    inv_alpha = 1.0 / alpha
    out_x[:] = inv_alpha * (x_x - 1j * (kx_r + 1j * kx_i) * p_out) / numel
    out_y[:] = inv_alpha * (x_y - 1j * (ky_r + 1j * ky_i) * p_out) / numel
    out_z[:] = inv_alpha * (x_z - 1j * (kz_r + 1j * kz_i) * p_out) / numel
    out_p[:] = p_out / numel


@cupy.fuse
def _cupy_inverse_staggered_acoustic_kernel(
    x_x, x_y, x_z, x_p,
    kx_r, kx_i,
    ky_r, ky_i,
    kz_r, kz_i,
    alpha, beta, numel,
    out_x, out_y, out_z, out_p,
):
    # Divergence: k_div = conj(k_grad)
    K_dot_v = ((kx_r - 1j * kx_i) * x_x
             + (ky_r - 1j * ky_i) * x_y
             + (kz_r - 1j * kz_i) * x_z)
    out_x[:] = (alpha * x_x + 1j * (kx_r + 1j * kx_i) * x_p) / numel
    out_y[:] = (alpha * x_y + 1j * (ky_r + 1j * ky_i) * x_p) / numel
    out_z[:] = (alpha * x_z + 1j * (kz_r + 1j * kz_i) * x_p) / numel
    out_p[:] = (1j * K_dot_v + beta * x_p) / numel
