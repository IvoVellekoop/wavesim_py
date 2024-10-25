import pytest

import numpy as np

from wavesim.functions import add
from wavesim.helmholtzdomain import HelmholtzDomain
from wavesim.multiarray import SparseArray
from wavesim.iteration import preconditioned_iteration, preconditioner, run_algorithm
from wavesim.array import Array, scale, inner_product, copy
from tests import domain_operator, relative_error, analytical_solution
from wavesim.numpyarray import NumpyArray
from wavesim.utilities import add_absorbing_boundaries
from . import random_vector, all_close, random_permittivity
from matplotlib import pyplot as plt

"""Tests to compare the result of Wavesim to analytical results"""


def test_no_propagation():
    """Basic test where the L-component is zero
    By manually removing the laplacian, we are solving the equation (2 π n / λ)² x = y
    """

    # construct a domain with a random permittivity
    shape = (2, 3, 4)
    x = random_vector(shape)
    xg = x.gather()
    permittivity = random_permittivity(shape)
    domain = HelmholtzDomain(
        permittivity=permittivity, pixel_size=0.25, wavelength=1.0, periodic=(False, False, True), boundary_width=0
    )
    # manually disable the propagator
    L1 = domain.shift * domain.scale + 1.0

    def propagator_replacement(data: Array, *, out: Array):
        """Applies the operator (L+1)^-1 x, with L only containing shift."""
        scale(1.0 / L1, data, 0.0, out=out)

    def inverse_propagator_replacement(data: Array, *, out: Array):
        """Applies the operator (L+1) x, with L only containing shift"""
        scale(L1, data, 0.0, out=out)

    domain.propagator = propagator_replacement
    domain.inverse_propagator = inverse_propagator_replacement

    # When running the algoirthm, we are now solving the system (2 π n / λ)² x = y

    # first check if all operators are correct
    k2 = (2 * np.pi / domain.wavelength) ** 2 * permittivity.gather()  # -(2 π n / λ)²
    B = 1.0 - (k2 - domain.shift) * domain.scale
    alpha = 0.75
    assert all_close(domain_operator(domain, "inverse_propagator")(x), xg * L1)
    assert all_close(domain_operator(domain, "propagator")(x), xg / L1)
    assert all_close(domain_operator(domain, "medium")(x), B * xg)
    y = domain_operator(domain, "forward")(x)
    assert all_close(y, k2 * xg)
    M = domain_operator(domain, "richardson", alpha=alpha, source=y)
    assert all_close(M(0), (domain.scale * alpha / L1) * B * y.gather())

    # invert the system, first by manually performing the richardson iteration
    x_wavesim = 0
    for _ in range(500):
        x_wavesim = M(x_wavesim)
    assert all_close(x_wavesim, x)

    # now use the run_algorithm function to do the same
    x_wavesim = run_algorithm(domain, y, threshold=1.0e-16)[0]
    assert all_close(x_wavesim, x)


@pytest.mark.parametrize("shape", [[32, 1, 1], [7, 15, 1], [13, 25, 46]])
@pytest.mark.parametrize("boundary_width", [0, 8])
def test_residual(shape, boundary_width: tuple[int, int, int]):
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
    domain = HelmholtzDomain(permittivity=permittivity, pixel_size=0.25, wavelength=1.0, boundary_width=boundary_width)

    # construct a source term
    source = SparseArray((NumpyArray(1.0, pos=np.array(shape) // 2, shape=(1, 1, 1)),), shape=shape)

    # Reset the field u to zero
    x = domain.allocate(0)
    out = domain.allocate()

    # compute initial residual
    add(x, source, out=x)
    preconditioner(domain, x, out=x)  # [x] = B(L+1)⁻¹y
    init_norm = inner_product(x, x)  # inverse of initial norm, 1 / norm([x])
    copy(0, out=x)  # Clear [x]

    residual_norm = preconditioned_iteration(domain, x, out=out, tmp=out, alpha=0.75, compute_norm2=True, source=source)

    assert np.allclose(residual_norm, init_norm)


@pytest.mark.parametrize(
    "n_domains, periodic",
    [
        ((1, 1, 1), (True, True, True)),  # periodic boundaries, wrapped field.
        ((1, 1, 1), (False, True, True)),  # wrapping correction (here and beyond)
        ((2, 1, 1), (False, True, True)),
        ((3, 1, 1), (False, True, True)),
    ],
)
def test_1d_analytical(n_domains, periodic):
    """Test for 1D free-space propagation. Compare with analytic solution"""
    wavelength = 1.0  # wavelength in micrometer (um)
    pixel_size = wavelength / 4  # pixel size in wavelength units
    n_size = (512, 1, 1)  # size of simulation domain (in pixels in x, y, and z direction)
    permittivity = NumpyArray(np.ones(n_size))
    boundary_width = 16  # width of the boundary in pixels
    boundary_widths = np.full((3, 2), boundary_width, dtype=np.int32)
    boundary_widths[np.array(periodic)] = 0
    permittivity = add_absorbing_boundaries(permittivity, boundary_widths, strength=1.0)

    # construct a source at the center of the domain
    source_point = NumpyArray(1.0, pos=permittivity.shape // 2, shape=(1, 1, 1))
    source = SparseArray((source_point,), shape=permittivity.shape)

    domain = HelmholtzDomain(permittivity=permittivity, pixel_size=pixel_size, wavelength=wavelength, periodic=periodic)

    u_computed = run_algorithm(domain, source, max_iterations=100)[0]
    if not periodic[0]:
        u_computed = u_computed[boundary_width:-boundary_width]
    if not periodic[1]:
        u_computed = u_computed[:, boundary_width:-boundary_width]
    if not periodic[2]:
        u_computed = u_computed[:, :, boundary_width:-boundary_width]
    u_computed = u_computed.squeeze()

    u_ref = analytical_solution(n_size[0], domain.pixel_size, wavelength)

    re = relative_error(u_computed, u_ref)
    print(f"Relative error: {re:.2e}")

    assert re <= 1.0e-3, f"Relative error: {re:.2e}"
    assert all_close(u_computed, u_ref, atol=1.0e-3, rtol=1.0e-3)
