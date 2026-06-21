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


@numba.njit(fastmath=True, cache=True)
def compute_acoustic_potential(
    c: NDArray[np.float32 | np.float64],
    rho: NDArray[np.float32 | np.float64],
    a: NDArray[np.float32 | np.float64],
    frequency: float,
) -> NDArray[np.complex64 | np.complex128]:
    """
    Computes the complex acoustic scattering potential from the sound speed, density, and absorption coefficient.
    todo: check if this conversion is correct

    Args:
        c: Sound speed (m/s) array.
        rho: Density (kg/m^3) array.
        a: Absorption coefficient (1/m) array.
        frequency: Frequency (Hz).

    Returns:
        numpy array with shape c.shape x 2, containing the complex speed of sound squared (including absorption) and rho
    """
    result = np.empty(c.shape + (2,), dtype=(np.complex128 if c.dtype == np.float64 else np.complex64))
    omega = 2.0 * np.pi * frequency
    return _compute_acoustic_potential(c, rho, a, omega, out=result)


@numba.njit(fastmath=True, cache=True)
def _compute_acoustic_potential(c, rho, a, omega, out):
    delta = 2.0 / omega * a * c
    c2_complex = c**2 / (1.0 - 1j * delta)
    kappa = 1.0 / (rho * c2_complex)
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
            - κ·ρ (complex) where κ is the modulus and ρ is the mass density.
            Equivalent to a complex sound speed squared (including absorption).
            This component is equivalent to the `permittivity` in the Helmholtz and Maxwell equations.
            To compute the complex sound speed from a real sound speed and absorption coefficient,
            use the `compute_acoustic_potential` helper function.
            - A density ρ (real).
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

        super().__init__(medium=medium, vector_shape=(4, *medium.full_shape))
        c_min = np.min(medium.center - medium.radius)
        # self._medium.check_pixel_size(c_min wavelength)
        if medium.pixel_size >= c_min / (2.0 * frequency):
            raise ValueError(
                f"Nyquist criterion violated: Pixel size ({medium.pixel_size}) must be < min(c)/(2*frequency) ({c_min / (2.0 * frequency)})"
            )

        self.omega = float(2.0 * np.pi * frequency)
        self.frequency = float(frequency)
        self.staggered = bool(staggered)
        scale, shift = self._medium._scale(base_scale=-0.95j)
        scale = np.array([scale[0], scale[0], scale[0], scale[1]]) / self.omega
        # omega is (not included in the medium scaling, so we need to divide by it here)
        self.scale = medium.backend.allocate(scale)
        self.shift = medium.backend.allocate(np.array([shift[0], shift[0], shift[0], shift[1]]))  # todo: reverse

        # =====================================================================
        # K-SPACE COORDINATES
        # construct kernels for the velocity components and for the pressure component
        # Use the scale for the pressure component ([1]), and keep track of the relative scale of the velocity component ([0])
        # =====================================================================
        # todo: computations here are just drafts/placeholders, not expected to be correct
        k_scale = -(1.0j * scale[-1]).real
        self.kernels = tuple(
            self.backend.allocate(k_scale * medium.coordinates_f(d)).roll_axis(d + 1, ndim=self.ndim)
            for d in range(self.ndim)
        )
        relative_scale_velocity = scale[0] / scale[1]
        alpha: complex = shift[0]
        beta: complex = shift[1]
        v_scale = relative_scale_velocity / alpha  # relative scale for the velocity components
        alpha_rel = alpha * relative_scale_velocity  # relative shift for the velocity components
        if isinstance(medium.backend, NumpyBackend):
            # todo: if staggered
            kx, ky, kz = tuple(k.d for k in self.kernels)  # type: ignore
            self._kernel = lambda x, out: _numba_acoustic_kernel(x.d, kx, ky, kz, alpha, beta, v_scale, out.d)
            self._inverse_kernel = lambda x, out: _numba_inverse_acoustic_kernel(
                x.d, kx, ky, kz, alpha_rel, beta, out.d
            )
        elif isinstance(self.backend, CupyBackend):
            kx, ky, kz = tuple(k.d for k in self.kernels)  # type: ignore
            # todo: if staggered
            self._kernel = lambda x, out: _cupy_acoustic_kernel(*x.d, kx, ky, kz, alpha, beta, v_scale, *out.d)
            self._inverse_kernel = lambda x, out: _cupy_inverse_acoustic_kernel(
                *x.d, kx, ky, kz, alpha_rel, beta, out.d
            )

        # if staggered:
        #     raise NotImplementedError("Staggered grid is not yet implemented in this version of the code.")
        #     rho_stag = []
        #     for d in range(self.ndim):
        #         # Our FFT convention evaluates at +1/2 pixel, so we average with the NEXT neighbor
        #         rho_stag.append(0.5 * (rho_data + np.roll(rho_data, -1, axis=d)))
        # else:
        #     rho_stag = [rho_data] * self.ndim

        # =====================================================================
        # 7. STAGGERED SHIFT OPERATORS (Fourier domain)
        # =====================================================================
        # S_d = exp(i * k_d * dx / 2)  — half-pixel shift in Fourier space
        # When staggered=False these are not used (separate kernel path).
        # if staggered:
        #     k_grad = []
        #     k_div = []
        #     for d in range(self.ndim):
        #         S_d = self.stagger_shift_f(d)
        #         k_d = kernels[d].gather()
        #         k_grad.append(new_like(rho, k_d * S_d))
        #         k_div.append(new_like(rho, k_d * np.conj(S_d)))
        #     self.k_grad = tuple(k_grad)
        #     self.k_div = tuple(k_div)

    def medium(self, x: Array, /, *, out: Array):
        # todo: test if speed is still ok
        if not x.is_full:
            copy(out, x)
            x = out
        if isinstance(x, NumpyArray):
            _numba_medium_kernel(x.d, self._medium.permittivity.d, out.d)  # type: ignore
        elif isinstance(x, CupyArray):
            _cupy_medium_kernel(*x.d, *self._medium.permittivity.d, *out.d)  # type: ignore
        else:
            raise ValueError(f"Unsupported array type {type(x)}")


@numba.njit(cache=True, fastmath=True)
def _numba_medium_kernel(x, b, out):
    b_v_complex = 1.0 + 1j * b[..., 0]
    out[0] = x[0] * b_v_complex
    out[1] = x[1] * b_v_complex
    out[2] = x[2] * b_v_complex
    out[3] = x[3] * b[..., 1]


@cupy.fuse()
def _cupy_medium_kernel(x, b, out):
    b_v_complex = 1.0 + 1j * b[..., 0]
    out[0] = x[0] * b_v_complex
    out[1] = x[1] * b_v_complex
    out[2] = x[2] * b_v_complex
    out[3] = x[3] * b[..., 1]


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


@numba.njit(cache=True, fastmath=True)
def _numba_acoustic_kernel(x, k_x, k_y, k_z, alpha, beta, v_scale, out):
    # todo: optimization possible
    # Divergence and |K|^2
    K_dot_v = k_x * x[0] + k_y * x[1] + k_z * x[2]
    K2 = k_x * k_x + k_y * k_y + k_z * k_z

    # Schur complement
    inv_mu = 1.0 / (K2 + alpha * beta)
    p_out = inv_mu * (alpha * x[3] - 1j * K_dot_v)

    # Back-substitute velocity
    out[0] = v_scale * (x[0] - 1j * k_x * p_out)
    out[1] = v_scale * (x[1] - 1j * k_y * p_out)
    out[2] = v_scale * (x[2] - 1j * k_z * p_out)
    out[3] = p_out


@numba.njit(cache=True, fastmath=True)
def _numba_inverse_acoustic_kernel(x, k_x, k_y, k_z, alpha_rel, beta, out):
    """Forward operator (L+1)x for testing/residuals."""
    K_dot_v = k_x * x[0] + k_y * x[1] + k_z * x[2]

    out[0] = alpha_rel * x[0] + 1j * k_x * x[3]
    out[1] = alpha_rel * x[1] + 1j * k_y * x[3]
    out[2] = alpha_rel * x[2] + 1j * k_z * x[3]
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


@numba.njit(cache=True, fastmath=True)
def _numba_staggered_acoustic_kernel(
    x, k_x, k_y, k_z, kx_grad, ky_grad, kz_grad, kx_div, ky_div, kz_div, alpha, beta, out
):
    # Divergence: K_dot_v uses backward-shifted wavenumbers
    K_dot_v = kx_div * x[0] + ky_div * x[1] + kz_div * x[2]

    # |K|^2 is the same as collocated (|S_d|^2 = 1)
    K2 = k_x * k_x + k_y * k_y + k_z * k_z

    # Schur complement (same denominator as collocated)
    inv_mu = 1.0 / (K2 + alpha * beta)
    p_out = inv_mu * (alpha * x[3] - 1j * K_dot_v)

    # Back-substitute velocity using forward-shifted wavenumbers
    inv_alpha = 1.0 / alpha
    out[0] = inv_alpha * (x[0] - 1j * kx_grad * p_out)
    out[1] = inv_alpha * (x[1] - 1j * ky_grad * p_out)
    out[2] = inv_alpha * (x[2] - 1j * kz_grad * p_out)
    out[3] = p_out


@numba.njit(cache=True, fastmath=True)
def _numba_inverse_staggered_acoustic_kernel(
    x, k_x, k_y, k_z, kx_grad, ky_grad, kz_grad, kx_div, ky_div, kz_div, alpha, beta, out
):
    """Forward staggered operator (L+1)x for testing/residuals."""
    K_dot_v = kx_div * x[0] + ky_div * x[1] + kz_div * x[2]

    out[0] = alpha * x[0] + 1j * kx_grad * x[3]
    out[1] = alpha * x[1] + 1j * ky_grad * x[3]
    out[2] = alpha * x[2] + 1j * kz_grad * x[3]
    out[3] = 1j * K_dot_v + beta * x[3]


# =========================================================================
#  CUPY KERNELS — only defined when CuPy is available
# =========================================================================


# --- Collocated CuPy kernels ---
@cupy.fuse
def _cupy_acoustic_kernel(
    vx,
    vy,
    vz,
    p,
    k_x,
    k_y,
    k_z,
    alpha,
    beta,
    out_vx,
    out_vy,
    out_vz,
    out_p,
):
    K_dot_v = k_x * vx + k_y * vy + k_z * vz
    K2 = k_x * k_x + k_y * k_y + k_z * k_z
    inv_mu = 1.0 / (K2 + alpha * beta)
    p_out = inv_mu * (alpha * p - 1j * K_dot_v)
    inv_alpha = 1.0 / alpha
    out_vx[:] = inv_alpha * (vx - 1j * k_x * p_out)
    out_vy[:] = inv_alpha * (vy - 1j * k_y * p_out)
    out_vz[:] = inv_alpha * (vz - 1j * k_z * p_out)
    out_p[:] = p_out


@cupy.fuse
def _cupy_inverse_acoustic_kernel(
    vx,
    vy,
    vz,
    p,
    k_x,
    k_y,
    k_z,
    alpha,
    beta,
    out_vx,
    out_vy,
    out_vz,
    out_p,
):
    K_dot_v = k_x * vx + k_y * vy + k_z * vz
    out_vx[:] = alpha * vx + 1j * k_x * p
    out_vy[:] = alpha * vy + 1j * k_y * p
    out_vz[:] = alpha * vz + 1j * k_z * p
    out_p[:] = 1j * K_dot_v + beta * p


# --- Staggered CuPy kernels ---
@cupy.fuse
def _cupy_staggered_acoustic_kernel(
    vx,
    vy,
    vz,
    p,
    k_x,
    k_y,
    k_z,
    kx_grad,
    ky_grad,
    kz_grad,
    kx_div,
    ky_div,
    kz_div,
    alpha,
    beta,
    out_vx,
    out_vy,
    out_vz,
    out_p,
):
    # Divergence
    K_dot_v = kx_div * vx + ky_div * vy + kz_div * vz
    # |K|^2 (unshifted, |S|^2=1)
    K2 = k_x * k_x + k_y * k_y + k_z * k_z
    # Schur complement
    inv_mu = 1.0 / (K2 + alpha * beta)
    p_out = inv_mu * (alpha * p - 1j * K_dot_v)
    # Back-substitute with gradient shift
    inv_alpha = 1.0 / alpha
    out_vx[:] = inv_alpha * (vx - 1j * kx_grad * p_out)
    out_vy[:] = inv_alpha * (vy - 1j * ky_grad * p_out)
    out_vz[:] = inv_alpha * (vz - 1j * kz_grad * p_out)
    out_p[:] = p_out


@cupy.fuse
def _cupy_inverse_staggered_acoustic_kernel(
    vx,
    vy,
    vz,
    p,
    k_x,
    k_y,
    k_z,
    kx_grad,
    ky_grad,
    kz_grad,
    kx_div,
    ky_div,
    kz_div,
    alpha,
    beta,
    out_vx,
    out_vy,
    out_vz,
    out_p,
):
    K_dot_v = kx_div * vx + ky_div * vy + kz_div * vz
    out_vx[:] = alpha * vx + 1j * kx_grad * p
    out_vy[:] = alpha * vy + 1j * ky_grad * p
    out_vz[:] = alpha * vz + 1j * kz_grad * p
    out_p[:] = 1j * K_dot_v + beta * p
