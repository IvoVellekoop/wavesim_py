import numpy as np
import pytest

from wavesim import Backend, Medium, Helmholtz, HelmholtzSplit, Maxwell, Acoustic, Domain, Array
from wavesim.engine import expand_input
from . import domain_operator, random_vector, random_permittivity, backends
from wavesim.utilities import all_close, full_matrix, expand_source_shape

""" Performs checks on the operators represented as matrices (accretivity, norm)."""

parameters = [
    {"n_size": (1, 1, 12), "n_domains": None, "n_boundary": 0, "periodic": (True, True, True)},  # params0
    {"n_size": (1, 1, 12), "n_domains": None, "n_boundary": 0, "periodic": (True, True, False)},  # params0
    {"n_size": (1, 1, 12), "n_domains": (1, 1, 1), "n_boundary": 0, "periodic": (True, True, True)},  # params2
    {"n_size": (1, 1, 32), "n_domains": (1, 1, 2), "n_boundary": 5, "periodic": (True, True, True)},  # params3
    {"n_size": (1, 32, 1), "n_domains": (1, 2, 1), "n_boundary": 5, "periodic": (True, True, True)},  # params4
    {"n_size": (1, 32, 1), "n_domains": (1, 2, 1), "n_boundary": 5, "periodic": (True, False, True)},  # params5
    {"n_size": (32, 1, 1), "n_domains": (2, 1, 1), "n_boundary": 5, "periodic": (True, True, True)},  # params6
    # test different-sized domains (commented out now since they are not too fast)
    # {"n_size": (128, 1, 1), "n_domains": (9, 1, 1), "n_boundary": 2, "periodic": (True, True, True)},  # params7
    # {"n_size": (1, 128, 1), "n_domains": (1, 9, 1), "n_boundary": 2, "periodic": (True, False, True)},  # params8
    # {"n_size": (23, 1, 1), "n_domains": (3, 1, 1), "n_boundary": 2, "periodic": (True, True, True)},  # params9
    # {"n_size": (23, 1, 1), "n_domains": (3, 1, 1), "n_boundary": 3, "periodic": (False, True, True)},  # params10
    # {"n_size": (1, 5, 19), "n_domains": (1, 1, 2), "n_boundary": 3, "periodic": (True, True, True)},  # params11
    # {"n_size": (1, 5, 19), "n_domains": (1, 1, 3), "n_boundary": 3, "periodic": (True, True, True)},  # params12
    # {"n_size": (1, 14, 19), "n_domains": (1, 2, 2), "n_boundary": 3, "periodic": (True, False, True)},  # params13
    # {"n_size": (8, 12, 8), "n_domains": (2, 3, 2), "n_boundary": 2, "periodic": (True, True, True)},  # params14
    # these parameters are very slow for test_accretivity and should be run only when needed
    # {"n_size": (12, 12, 12), "n_domains": (2, 2, 2), "n_boundary": 3, "periodic": (False, False, True)},  # params16
    # {"n_size": (17, 30, 1), "n_domains": (2, 3, 1), "n_boundary": 3, "periodic": (True, True, True)},  # params14
    # {"n_size": (8, 8, 8), "n_domains": (2, 2, 2), "n_boundary": 2, "periodic": (False, False, True)},  # params14
    # {'n_size': (18, 24, 18), 'n_domains': (2, 3, 2), 'n_boundary': 3, 'periodic': (True, True, True)}, # params17
    # {'n_size': (17, 23, 19), 'n_domains': (2, 3, 2), 'n_boundary': 3, 'periodic': (True, True, True)}, # params18
    #    {"n_size": (32, 1, 1), "n_domains": (2, 1, 1), "n_boundary": 5, "periodic": (False, True, True)},  # params7
    #    {"n_size": (1, 1, 32), "n_domains": (1, 1, 2), "n_boundary": 5, "periodic": (True, True, False)},  # params4
]


def construct_domain(
    n_size,
    n_domains,
    n_boundary,
    backend: Backend,
    periodic=(False, False, True),
    permittivity=None,
    boundary_widths=5,
    type="helmholtz",
) -> Domain:
    """Construct a domain or multi-domain"""
    if type == "acoustic":
        n_size = tuple(n_size) + (2,)
        m_type = "diagonal"
        # boundary_strength_relative = (0.5, 0.0)
    else:
        m_type = "scalar"
        # boundary_strength_relative = 0.5

    if permittivity is None:
        permittivity = random_permittivity(n_size, backend)
    medium = Medium(
        permittivity=permittivity,
        pixel_size=0.25,
        periodic=periodic,
        backend=backend,
        boundary_widths=boundary_widths,
        n_domains=n_domains,
        type=m_type,
        # boundary_strength_relative=boundary_strength_relative,
    )
    if n_domains is not None:
        if type == "helmholtz":
            return HelmholtzSplit(permittivity=medium, wavelength=1.0, buffer_width=n_boundary)
        else:
            pytest.skip(f"Domain decomposition not implemented for {type}")

    if type == "helmholtz":
        return Helmholtz(permittivity=medium, wavelength=1.0)
    elif type == "maxwell":
        return Maxwell(permittivity=medium, wavelength=1.0)
    elif type == "acoustic":
        return Acoustic(medium=medium, frequency=0.5)
    else:
        raise ValueError(f"Unknown domain type {type}")


@pytest.mark.parametrize("type", ["helmholtz", "maxwell", "acoustic"])
@pytest.mark.parametrize("backend", backends)
@pytest.mark.parametrize("params", parameters)
def test_operators(backend, params, type):
    """Check that operator definitions are consistent:
    - forward = inverse_propagator - medium: A= L + 1 - B
    - preconditioned_operator = preconditioned(operator)
    - richardson = x + α (Γ⁻¹b - Γ⁻¹A x)
    """
    np.random.seed(1234)
    domain = construct_domain(**params, backend=backend, type=type)
    x = random_vector(domain.vector_shape, backend)
    B = domain_operator(domain, "medium")
    L1 = domain_operator(domain, "inverse_propagator")
    L1inv = domain_operator(domain, "propagator")
    A = domain_operator(domain, "forward")

    # verify that (L+1)⁻¹(L+1)x = x
    assert all_close(L1inv(L1(x)), x, plot=True)

    # verify that
    # A = pre⁻¹ (L+V) post⁻¹
    # by computing pre·(A(post·x))  = (L+1 - B) x
    x_phys = domain.allocate(None)  # x_phys is in physical field units
    x.multiply(domain.post_scale, out=x_phys)
    Ax_phys = A(x_phys)  # A(post·x)
    Ax = domain.allocate(None)
    Ax_phys.multiply(domain.pre_scale, out=Ax)  # Ax = (L+V)x

    # compare to applying L+1-(1-V) directly
    L1x = L1(x)
    Bx = B(x)
    assert all_close(Ax.gather(), L1x.gather() - Bx.gather())

    # 'preconditioned_operator' = (Γ⁻¹ A post) expects scaled units as input (x)
    # 'preconditioner' = Γ⁻¹y=B(L+1)⁻¹ pre y expects physical source units as input (as produced by A(x_phys))
    ΓA = domain_operator(domain, "preconditioned_operator")
    ΓAx = ΓA(x)
    Γ = domain_operator(domain, "preconditioner")
    assert all_close(ΓAx, Γ(Ax_phys), plot=True)

    α = 0.1
    b = random_vector(domain.vector_shape, backend)
    Γb = Γ(b)
    # adjust sign if needed
    b.multiply(domain.source_scale, out=b)
    b.divide(domain.pre_scale, out=b)
    M = domain_operator(domain, "richardson", source=b, alpha=α)
    assert all_close(M(0), α * Γb.gather())

    # compute Richardson iteration x + α(Γb - ΓAx)
    residual = domain.allocate(None)
    Γb.subtract(ΓAx, out=residual)
    residual.scale(α, offset=x, out=residual)
    assert all_close(M(x), residual)  # x.to(residual.device) + α * residual)


@pytest.mark.parametrize("backend", backends)
def test_accretivity_homogeneous(backend):
    permittivity = np.ones((128, 1, 1), dtype=np.complex64)  # permittivity (refractive index squared) of 1
    domain = construct_domain(
        n_size=(512, 1, 1),
        n_domains=(2, 1, 1),
        n_boundary=8,
        boundary_widths=20,
        backend=backend,
        periodic=(False, True, True),
        permittivity=permittivity,
    )
    source = domain.allocate(0)
    assert_accretive(domain_operator(domain, "propagator"), "(L + 1)^-1", real_min=0.0)
    assert_accretive(domain_operator(domain, "medium"), "B", norm_max=0.96, norm_offset=1.0)
    assert_accretive(domain_operator(domain, "forward"), "A", real_min=-1e-6, post_scale=domain.post_scale)
    assert_accretive(domain_operator(domain, "inverse_propagator"), "L + 1", real_min=1.0 - 1e-6)
    assert_accretive(domain_operator(domain, "preconditioned_operator"), "ΓA", norm_max=1.0, norm_offset=1.0)
    assert_accretive(domain_operator(domain, "richardson", alpha=0.75, source=source), "1- α ΓA", norm_max=1.0)


@pytest.mark.parametrize("type", ["helmholtz", "maxwell", "acoustic"])
@pytest.mark.parametrize("backend", backends)
@pytest.mark.parametrize("params", parameters)
def test_accretivity(backend, params, type):
    """Checks norm and lower bound of real part for various operators

    B (medium) should have real part between -0.05 and 1.0 (if we don't put the absorption in V0. If we do, the upper
    limit may be 1.95)
        The operator B-1 should have a norm of less than 0.95

    L + 1 (inverse propagator) should be accretive with a real part of at least 1.0
    (L+1)^-1 (propagator) should be accretive with a real part of at least 0.0
    A (forward) should be accretive with a real part of at least 0.0
    ΓA (preconditioned_operator) should be such that 1-ΓA is a contraction (a norm of less than 1.0)

    We include a small tolerance of 1e-6 to account for numerical errors.
    """
    np.random.seed(1234)
    domain = construct_domain(backend=backend, type=type, **params)
    source = domain.allocate(0)
    assert_accretive(domain_operator(domain, "propagator"), "(L + 1)^-1", real_min=0.0)
    assert_accretive(domain_operator(domain, "medium"), "B", norm_max=0.96, norm_offset=1.0)
    assert_accretive(domain_operator(domain, "forward"), "A", real_min=-1e-6, post_scale=domain.post_scale)
    assert_accretive(domain_operator(domain, "inverse_propagator"), "L + 1", real_min=1.0 - 1e-6)
    assert_accretive(domain_operator(domain, "preconditioned_operator"), "ΓA", norm_max=1.0, norm_offset=1.0)
    assert_accretive(domain_operator(domain, "richardson", alpha=0.75, source=source), "1- α ΓA", norm_max=1.0)


def assert_accretive(operator, name, *, real_min=None, real_max=None, norm_max=None, norm_offset=None, post_scale=None):
    """Helper function to check if an operator is accretive, and to compute the norm around a given offset.
    This function constructs a full matrix from the operator, so it only works if the domain is not too large.
    """
    M = full_matrix(operator)
    if post_scale is not None:
        if isinstance(post_scale, Array):  # post_scale is a diagonal matrix
            post_scale = post_scale.gather().reshape(-1, 1)
            M_scaled = post_scale * M.reshape(len(post_scale), -1)
            M = M_scaled.reshape(M.shape)
        else:
            M *= post_scale

    # import matplotlib.pyplot as plt
    # eigs = np.linalg.eigvals(M)
    # plt.plot(eigs.real, eigs.imag, "+")

    if norm_max is not None:
        if norm_offset is not None:
            np.fill_diagonal(M, M.diagonal() - norm_offset)
        norm = np.linalg.norm(M, ord=2)
        print(f"norm {norm:.2e}")
        assert norm <= norm_max, f"operator {name} has norm {norm} > {norm_max}"

    if real_min is not None or real_max is not None:
        M += M.conj().T  # this is 2 × the hermitian part of the operator
        eigs = 0.5 * np.linalg.eigvalsh(M)
        if norm_offset is not None:
            eigs += norm_offset
        if real_min is not None:
            acc = eigs.min()
            print(f"acc {acc:.2e}")
            assert acc >= real_min, f"operator {name} is not accretive, min λ_(A+A*) = {acc} < {real_min}"
        if real_max is not None:
            acc = eigs.max()
            print(f"acc {acc:.2e}")
            assert acc <= real_max, (
                f"operator {name} has eigenvalues that are too large, " f"max λ_(A+A*) = {acc} > {real_max}"
            )
