import pytest

import numpy as np

from wavesim.helmholtzdomain import HelmholtzDomain
from wavesim.multiarray import SparseArray
from wavesim.iteration import preconditioned_iteration, preconditioner, run_algorithm
from wavesim.functions import scale
from tests import domain_operator, relative_error, analytical_solution
from wavesim.numpyarray import NumpyArray, Array
from wavesim.utilities import add_absorbing_boundaries
from . import random_vector, allclose, random_permittivity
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
    domain = HelmholtzDomain(permittivity=permittivity, pixel_size=0.25, wavelength=1.0, boundary_width=(0, 0, 0))

    # manually disable the propagator
    L1 = domain.shift * domain.scale + 1.0

    def propagator_replacement(data: Array, *, out: Array):
        """Applies the operator (L+1)^-1 x, with L only containing shift."""
        scale(1.0 / L1, data, out=out)

    def inverse_propagator_replacement(data: Array, *, out: Array):
        """Applies the operator (L+1) x, with L only containing shift"""
        scale(L1, data, out=out)

    domain.propagator = propagator_replacement
    domain.inverse_propagator = inverse_propagator_replacement

    # When running the algoirthm, we are now solving the system (2 π n / λ)² x = y

    # first check if all operators are correct
    k2 = (2 * np.pi / domain.wavelength) ** 2 * permittivity.gather()  # -(2 π n / λ)²
    B = 1.0 - (k2 - domain.shift) * domain.scale
    alpha = 0.75
    assert allclose(domain_operator(domain, "inverse_propagator")(x), xg * L1)
    assert allclose(domain_operator(domain, "propagator")(x), xg / L1)
    assert allclose(domain_operator(domain, "medium")(x), B * xg)
    y = domain_operator(domain, "forward")(x)
    assert allclose(y, k2 * xg)
    M = domain_operator(domain, "richardson", alpha=alpha, source=y)
    assert allclose(M(0), (domain.scale * alpha / L1) * B * y.gather())

    # invert the system, first by manually performing the richardson iteration
    x_wavesim = 0
    for _ in range(500):
        x_wavesim = M(x_wavesim)
    assert allclose(x_wavesim, x)

    # now use the run_algorithm function to do the same
    x_wavesim = run_algorithm(domain, y, threshold=1.0e-16)[0]
    assert allclose(x_wavesim, x)


@pytest.mark.parametrize("shape", [[32, 1, 1], [7, 15, 1], [13, 25, 46]])
@pytest.mark.parametrize("boundary_widths", [(0, 0, 0), (10, 0, 0)])
def test_residual(shape, boundary_widths: tuple[int, int, int]):
    """Check that the residual_norm at first iteration == 1
    residual_norm is normalized with the preconditioned source
    residual_norm = norm ( B(x - (L+1)⁻¹ (B·x + c·y)) )
    norm of preconditioned source = norm( B(L+1)⁻¹y )
    """
    # construct a random permittivity n²
    permittivity = random_permittivity(shape)

    # return permittivity (n²) with boundaries, and boundary_widths in format (ax0, ax1, ax2)
    permittivity = add_absorbing_boundaries(
        permittivity, boundary_widths
    )  # permittivity is n², but uses the same variable n

    # construct a simulation
    domain = HelmholtzDomain(permittivity=permittivity, pixel_size=0.25, wavelength=1.0, boundary_width=boundary_widths)

    # construct a source term
    source = SparseArray(NumpyArray(1.0, pos=[np.array(shape) // 2]), shape=shape)

    # Reset the field u to zero
    x = domain.allocate(0)
    out = domain.allocate()

    # compute initial residual
    add(x, source, out=x)
    preconditioner(domain, x, out=x)  # [x] = B(L+1)⁻¹y
    init_norm = inner_product(x, x)  # inverse of initial norm, 1 / norm([x])
    x.set(0)  # Clear [x]

    residual_norm = preconditioned_iteration(domain, x, x, out=out, alpha=0.75, compute_norm2=True)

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
    n = np.ones(n_size, dtype=np.complex64)
    boundary_widths = 16  # width of the boundary in pixels
    # return permittivity (n²) with boundaries, and boundary_widths in format (ax0, ax1, ax2)
    n, boundary_array = add_absorbing_boundaries(
        n**2, boundary_widths
    )  # permittivity is n², but uses the same variable n

    indices = torch.tensor([[0 + boundary_array[i] for i, v in enumerate(n_size)]]).T  # Location: center of the domain
    values = torch.tensor([1.0])  # Amplitude: 1
    n_ext = tuple(np.array(n_size) + 2 * boundary_array)
    source = torch.sparse_coo_tensor(indices, values, n_ext, dtype=torch.complex64)

    # domain = HelmholtzDomain(permittivity=n, periodic=periodic, wavelength=wavelength)
    domain = MultiDomain(
        permittivity=n, periodic=periodic, wavelength=wavelength, pixel_size=pixel_size, n_domains=n_domains
    )
    u_computed = run_algorithm(domain, source, max_iterations=10000)[0]
    u_computed = u_computed.squeeze()[boundary_widths:-boundary_widths]
    u_ref = analytical_solution(n_size[0], domain.pixel_size, wavelength)

    re = relative_error(u_computed.cpu().numpy(), u_ref)
    print(f"Relative error: {re:.2e}")

    assert re <= 1.0e-3, f"Relative error: {re:.2e}"
    assert allclose(u_computed, u_ref, atol=1.0e-3, rtol=1.0e-3)
