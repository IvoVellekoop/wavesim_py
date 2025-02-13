import pytest

import numpy as np
from matplotlib import pyplot as plt

from wavesim.engine import Array, scale, inner_product, norm_squared, copy, add, SparseArray, NumpyArray, BlockArray, CupyArray
from wavesim.helmholtzdomain import HelmholtzDomain
from wavesim.utilities import add_absorbing_boundaries
from wavesim.iteration import preconditioned_iteration, preconditioner, preconditioned_richardson
from tests import domain_operator, analytical_solution, relative_error
from . import random_vector, all_close, random_permittivity

"""Tests to compare the result of Wavesim to analytical results"""


def test_no_propagation():
    """Basic test where the L-component is zero
    By manually removing the laplacian, we are solving the equation (2 π n / λ)² x = y
    """

    # construct a domain with a random permittivity
    shape = (2, 3, 4)
    x = random_vector(shape)
    wavelength = 0.7
    xg = x.gather()
    permittivity = random_permittivity(shape)
    k2 = (2 * np.pi / wavelength) ** 2 * permittivity.gather()  # -(2 π n / λ)²
    domain = HelmholtzDomain(
        permittivity=permittivity,
        pixel_size=0.25,
        wavelength=wavelength,
        periodic=(True, True, True),
        boundary_width=0,
    )
    # manually disable the propagator
    L1 = domain.shift.value

    def propagator_replacement(data: Array, *, out: Array):
        """Applies the operator (L+1)^-1 x, with L only containing shift."""
        scale(1.0 / L1, data, out=out)

    def inverse_propagator_replacement(data: Array, *, out: Array):
        """Applies the operator (L+1) x, with L only containing shift"""
        scale(L1, data, out=out)

    domain.propagator = propagator_replacement
    domain.inverse_propagator = inverse_propagator_replacement

    # When running the algorithm, we are now solving the system (2 π n / λ)² x = y

    # first check if all operators are correct
    B = domain.shift.value - k2 * domain.scale
    alpha = 0.75
    assert all_close(domain_operator(domain, "inverse_propagator")(x), xg * L1)
    assert all_close(domain_operator(domain, "propagator")(x), xg / L1)
    assert all_close(domain_operator(domain, "medium")(x), B * xg)
    y = domain_operator(domain, "forward")(x)
    assert all_close(y, k2 * xg)
    M = domain_operator(domain, "richardson", alpha=alpha, source=y)
    assert all_close(M(0), (-domain.scale * alpha / L1) * B * y.gather())

    scale(-1.0, x, out=x)  # x = -x to compensate for negative source in the richardson iteration

    # invert the system, first by manually performing the richardson iteration
    x_wavesim = 0
    for _ in range(500):
        x_wavesim = M(x_wavesim)
    assert all_close(x_wavesim, x)

    # now use the run_algorithm function to do the same
    x_wavesim = preconditioned_richardson(domain, y, threshold=1.0e-16)[0]
    assert all_close(x_wavesim, x)


def callback_1d(domain, iteration, x, /, *, residual_norm, max_iterations, threshold, **kwargs):
    """Callback function for the preconditioned Richardson iteration

    Generates the following plots:
    - the real and imaginary part of the scattering potential domain._Bscat
    - the real and imaginary part of the field x
    """
    if iteration == 0:
        plt.figure()
        plt.subplot(2, 2, 1)
        B = domain.B_scat.gather().squeeze()
        c = domain.coordinates(0).squeeze()
        plt.plot(c, B.real, label="Re(B)")
        plt.plot(c, B.imag, label="Im(B)")
        plt.legend()

    if iteration % 20 == 0 or iteration == -1:
        xg = x.gather().squeeze()
        c = domain.coordinates(0).squeeze()
        plt.subplot(2, 2, 2)
        plt.cla()
        plt.plot(c, xg.real, label="Re(x)")
        plt.plot(c, xg.imag, label="Im(x)")
        plt.legend()
        plt.title(f"Iteration {iteration} ({max_iterations}), residual norm {residual_norm:.2e} ({threshold:.2e})")
        plt.draw()
        plt.pause(0.001)


@pytest.mark.parametrize("shape", [[32, 1, 1], [7, 15, 1], [13, 25, 46]])
@pytest.mark.parametrize("boundary_width", [0, 8])
def test_residual(shape: tuple[int, ...], boundary_width: int):
    """Check that the residual_norm at first iteration == 1
    residual_norm is normalized with the preconditioned source
    residual_norm = norm ( B(x - (L+1)⁻¹ (B·x + c·y)) )
    norm of preconditioned source = norm( B(L+1)⁻¹y )
    """
    # construct a random permittivity n²
    permittivity = random_permittivity(shape)

    # return permittivity (n²) with boundaries, and boundary_widths in format (ax0, ax1, ax2)
    permittivity = add_absorbing_boundaries(
        permittivity, boundary_width, strength=1.0
    )  # permittivity is n², but uses the same variable n

    # construct a simulation
    domain = HelmholtzDomain(
        permittivity=permittivity,
        pixel_size=0.25,
        wavelength=1.0,
        boundary_width=boundary_width,
        periodic=(True, True, True),
    )

    # construct a source term
    source = SparseArray.point(at=np.array(shape) // 2, shape=shape)

    # Reset the field u to zero
    x = domain.allocate(0)
    out = domain.allocate()
    buffers = domain.allocate_buffers()

    # compute initial residual
    add(x, source, out=x)
    preconditioner(domain, x, out=x, buffers=buffers)  # [x] = B(L+1)⁻¹y
    init_norm = norm_squared(x)  # inverse of initial norm, 1 / norm([x])
    copy(0, out=x)  # Clear [x]

    residual_norm = preconditioned_iteration(
        domain, x, out=out, tmp=out, alpha=0.75, compute_norm2=True, source=source, buffers=buffers
    )

    assert np.allclose(residual_norm, init_norm)


@pytest.mark.parametrize(
    "n_domains",
    [
        None,  # periodic boundaries, wrapped field.
        (1, 1, 1),  # wrapping correction (here and beyond)
        (2, 1, 1),
        (3, 1, 1),
    ],
)
@pytest.mark.parametrize("factory", [NumpyArray, CupyArray])  # NumpyArray for CPU, CupyArray for GPU acceleration
def test_1d_analytical(n_domains: tuple[int, ...], factory):
    """Test for 1D free-space propagation. Compare with analytic solution"""
    wavelength = 1.0  # wavelength in micrometer (um)
    periodic = (False, True, True)
    pixel_size = wavelength / 4  # pixel size in wavelength units
    n_size = (512, 1, 1)  # size of simulation domain (in pixels in x, y, and z direction)
    permittivity = NumpyArray(np.ones(n_size))
    boundary_width = 20  # width of the boundary in pixels
    boundary_widths = np.full((3, 2), boundary_width, dtype=np.int32)
    boundary_widths[np.array(periodic)] = 0
    permittivity = add_absorbing_boundaries(permittivity, boundary_widths, strength=1.0)
    permittivity = factory(permittivity)

    # construct a source at the center of the domain
    source_pos = np.asarray(n_size) // 2
    source = SparseArray.point(at=source_pos, shape=permittivity.shape)

    if n_domains is not None:
        permittivity = BlockArray(permittivity, n_domains=n_domains, factories=factory)
    domain = HelmholtzDomain(permittivity=permittivity, pixel_size=pixel_size, periodic=periodic, 
                             wavelength=wavelength, boundary_width=boundary_width)

    u_computed = preconditioned_richardson(domain, source, max_iterations=2000)[0].squeeze()

    c = domain.coordinates(0).squeeze()
    c = c - c[source_pos[0]]
    u_ref = analytical_solution(c, wavelength)
    roi = slice(boundary_width, -boundary_width)
    assert relative_error(u_computed[roi], u_ref[roi]) < 1.0e-3
    assert all_close(u_computed[roi], u_ref[roi], rtol=4e-2)  # todo: error is too high
