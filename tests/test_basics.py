import numpy as np
from numpy.typing import NDArray
import pytest

from wavesim.engine import (
    SparseArray,
    BlockArray,
)
from wavesim.engine import copy
from wavesim.engine.array import Backend
from wavesim.engine.blockarray import split_equally
from wavesim.engine.medium import Medium
from wavesim.helmholtzdomain import Helmholtz
from wavesim.helmholtzsplit import HelmholtzSplit
from wavesim.utilities import all_close, laplace_kernel_1d
from . import random_vector, random_permittivity, backends

""" Performs a set of basic consistency checks for the Domain class and the HelmholtzBase multi-domain class. """


def construct_domain(permittivity, n_domains, periodic, backend, boundary_width=8) -> Helmholtz | HelmholtzSplit:
    """Construct a domain or multi-domain

    The permittivity data is copied so that the original data can still be used for testing.
    """
    medium = Medium(
        permittivity,
        boundary_widths=boundary_width,
        periodic=periodic,
        backend=backend,
        pixel_size=0.25,
        n_domains=n_domains,
    )
    if n_domains is not None:
        return HelmholtzSplit(permittivity=medium, wavelength=1.0)
    else:
        return Helmholtz(permittivity=medium, wavelength=1.0)


@pytest.mark.parametrize("backend", backends)
@pytest.mark.parametrize("shape", [(128, 100, 93), (50, 49, 1)])
@pytest.mark.parametrize("n_domains", [None, (1, 1, 1), (3, 2, 1)])
def test_basics(backend: Backend, shape: tuple[int, int, int], n_domains: tuple[int, int, int] | None):
    """Tests the basic functionality of the Domain and MultiDomain classes

    Tests constructing a domain, subdividing data over subdomains,
    concatenating data from the subdomains, adding sparse sources,
    and computing the inner product.
    """

    # construct the (multi-) domain operator
    permittivity = random_permittivity(shape, backend)
    domain = construct_domain(permittivity, n_domains, periodic=True, backend=backend)
    assert domain.vector_shape == shape
    assert domain.pixel_size == (0.25, 0.25, 0.25)
    assert domain.wavelength == 1.0
    assert domain.periodic == (True, True, True)

    # test coordinates
    for dim in range(3):
        coordinates = domain.coordinates(dim)
        assert coordinates.shape[dim] == shape[dim]
        assert coordinates.size == shape[dim]

        coordinates_f = domain.coordinates_f(dim)
        assert coordinates_f.shape == coordinates.shape
        assert coordinates_f[0, 0, 0] == 0

        if shape[dim] > 1:
            assert all_close(coordinates.flatten()[1] - coordinates.flatten()[0], domain.pixel_size[dim])
            assert all_close(
                coordinates_f.flatten()[1] - coordinates_f.flatten()[0],
                2.0 * np.pi / (shape[dim] * domain.pixel_size[dim]),
            )

    # perform some very basic checks
    # mainly, this tests if the partitioning and composition works correctly
    x = np.random.uniform(size=shape)
    ax = domain.allocate(x)
    assert all_close(x, ax)


@pytest.mark.parametrize("pixel_size", [1.0, 0.25])
@pytest.mark.parametrize("size", [1024, 1025])
def test_laplace_kernel(pixel_size, size):
    kernel = laplace_kernel_1d(pixel_size, size)
    kernel = np.fft.fft(kernel, axis=0)
    correct_kernel = -((2 * np.pi * np.fft.fftfreq(size, pixel_size)) ** 2)
    # a small difference is possible because the correct kernel assumes periodic boundaries, so it is not 100% correct for the non-periodic case.
    assert all_close(kernel[1:], correct_kernel[1:], rtol=0.01, atol=1e-4)


@pytest.mark.parametrize("backend", backends)
@pytest.mark.parametrize("n_size", [(128, 100, 93), (50, 49, 1)])
@pytest.mark.parametrize("n_domains", [None, (1, 1, 1), (3, 2, 1)])
def test_propagator(backend, n_size, n_domains):
    """Tests the forward and inverse propagator

    The wavesim algorithm only needs the propagator (L+1)^(-1) to be implemented.
    For testing, and for evaluating the final residue, the Domain and MultiDomain classes
    also implement the 'inverse propagator L+1', which is basically the homogeneous part of the forward operator A.

    This test checks that the forward and inverse propagator are consistent, namely (L+1)^(-1) (L+1) x = x.

    Note that the propagator is domain-local, so the wrapping correction and domain
    transfer functions are not tested here.
    """

    # construct the (multi-) domain operator
    permittivity = random_permittivity(n_size, backend)
    domain = construct_domain(permittivity, n_domains, periodic=(True, True, True), backend=backend)

    # assert that (L+1) (L+1)^-1 x = x
    # note that this also tests the transfer corrections in the multi-domain case
    x_orig = random_vector(n_size, backend=backend)
    x = domain.allocate(None)
    ulptol = 3 * np.sqrt(np.log2(x.size))  # tolerance for fft
    copy(x, x_orig)
    domain.propagator(x, out=x)
    domain.inverse_propagator(x, out=x)
    assert all_close(x, x_orig, ulptol=ulptol)

    # also assert that (L+1)^-1 (L+1) x = x, use different slots for input and output
    y = domain.allocate(None)
    x_orig = domain.allocate(x_orig.gather())
    domain.inverse_propagator(x_orig, out=y)
    domain.propagator(y, out=y)
    assert all_close(y, x_orig, ulptol=ulptol)

    # for the non-decomposed case, test if the propagator gives the correct value
    if n_domains is None:
        n_size = np.asarray(n_size)
        # choose |k| <  Nyquist, make sure k is at exact grid point in Fourier space
        for k_relative in ((0, 0, 0), (0.2, -0.15, 0.4), (0, 0, 0.5)):
            k = 2 * np.pi * np.round(n_size * k_relative) / n_size  # in 1/pixels
            k[n_size == 1] = 0.0
            plane_wave = np.exp(
                1j
                * (
                    k[0] * np.arange(n_size[0]).reshape(-1, 1, 1)
                    + k[1] * np.arange(n_size[1]).reshape(1, -1, 1)
                    + k[2] * np.arange(n_size[2]).reshape(1, 1, -1)
                )
            )
            x = domain.allocate(plane_wave)
            domain.inverse_propagator(x, out=x)
            result = x
            laplace_kernel = (
                -(k[0] ** 2 + k[1] ** 2 + k[2] ** 2) / domain.pixel_size[0] ** 2
            )  # -∇² [negative of laplace kernel]
            correct_result = (domain.post_scale * laplace_kernel + domain.shift) * plane_wave  # L+1 =  scale·(-∇²) + 1.
            # note: the result is not exactly the same because wavesim is using the real-space kernel, and we compare to
            # the Fourier-space kernel
            assert all_close(result, correct_result, rtol=0.01)


@pytest.mark.parametrize("backend", backends)
def test_basic_wrapping(backend: Backend):
    """Simple test if the wrapping correction is applied at the correct position.

    Constructs a 1-D domain and splits it in two. A source is placed at the right edge of the left domain.
    This test does not check if the values of the correction are computed correctly
    """

    # Construct the source and the domain
    shape = (24, 1, 1)
    n_domains = (2, 1, 1)
    n_boundary = 2
    source = SparseArray.point(at=(shape[0] // 2 - 1, 0, 0), shape=shape, backend=backend)
    permittivity = backend.allocate(1.0, shape=shape, is_complex=True)
    medium = Medium(
        permittivity,
        boundary_widths=1,  # absorbing boundaries
        periodic=(False, True, True),
        backend=backend,
        pixel_size=0.25,
        domain_boundaries=split_equally(shape, n_domains),
    )
    domain = HelmholtzSplit(permittivity=medium, wavelength=1.0, buffer_width=n_boundary)

    # Add the source to a zero-filled array, check if the array is split  correctly and the source was added correctly
    x = domain.allocate(0)
    assert isinstance(x, BlockArray)
    assert x.shape == medium.full_shape

    source.add(x, out=x)
    left = x.blocks[0, 0, 0].gather()
    right = x.blocks[1, 0, 0].gather()
    total = x.gather()

    assert all_close(np.concat([left, right]), total)
    assert np.all(right == 0.0)
    assert np.all(left[:-2] == 0.0)
    assert left[-1] == 1.0

    # Apply the wrapping correction and check if the source is wrapped around
    y = domain.allocate(None)
    domain.medium(x, out=y)

    # The buffers for wrapping/transfer corrections are all 3x3x3 matrices that store the corrections for each edge of the domain.
    # The coordinates -1 and 1 correspond to the left and right edges of the domains, respectively.
    # The `computed_corrections` buffer holds the outgoing correction.
    # The `wrapping_in` buffer references elements of the `computed_corrections` buffer, with left and right swapped.
    # The `from_neighbor` buffer holds the incoming correction from the neighboring domain.
    # The `to_neighbor` buffer references elements of the `from_neighbor` buffer.
    #     At +1, we have a reference to the left edge of the neighbor on the right.
    #     At -1, we have a reference to the right edge of the neighbor on the left.
    from_neighbor_l = domain.domains[0, 0, 0].buffers["from_neighbor"]
    from_neighbor_r = domain.domains[1, 0, 0].buffers["from_neighbor"]
    to_neighbor_l = domain.domains[0, 0, 0].buffers["to_neighbor"]
    to_neighbor_r = domain.domains[1, 0, 0].buffers["to_neighbor"]
    computed_corrections_l = domain.domains[0, 0, 0].buffers["computed_corrections"]
    computed_corrections_r = domain.domains[1, 0, 0].buffers["computed_corrections"]
    wrapping_in_l = domain.domains[0, 0, 0].buffers["wrapping_in"]
    wrapping_in_r = domain.domains[1, 0, 0].buffers["wrapping_in"]

    # these buffers should have two buffers that are not None
    for b in [computed_corrections_l, computed_corrections_r, wrapping_in_l, wrapping_in_r]:
        assert np.sum(b == None) == 25

    # these buffers should have only one buffer that is not None
    for b in [from_neighbor_l, from_neighbor_r, to_neighbor_l, to_neighbor_r]:
        assert np.sum(b == None) == 26

    # check the non-None buffers are at the correct positions
    assert wrapping_in_l[-1, 0, 0] is not None
    assert wrapping_in_l[1, 0, 0] is not None
    assert wrapping_in_r[-1, 0, 0] is not None
    assert wrapping_in_r[1, 0, 0] is not None
    assert from_neighbor_l[1, 0, 0] is not None
    assert from_neighbor_r[-1, 0, 0] is not None

    # check that domains are aliased correctly.
    assert wrapping_in_l[-1, 0, 0].shape == (n_boundary, 1, 1)
    assert wrapping_in_l[1, 0, 0] is computed_corrections_l[-1, 0, 0]
    assert wrapping_in_l[-1, 0, 0] is computed_corrections_l[1, 0, 0]
    assert wrapping_in_r[1, 0, 0] is computed_corrections_r[-1, 0, 0]
    assert wrapping_in_r[-1, 0, 0] is computed_corrections_r[1, 0, 0]
    assert from_neighbor_l[1, 0, 0] is to_neighbor_r[-1, 0, 0]
    assert from_neighbor_r[-1, 0, 0] is to_neighbor_l[1, 0, 0]

    # The transfer term from right to left should be 0.0 since the right subdomain is empty
    # also, the wrapping corrections within the right domain should be 0.0
    assert all_close(wrapping_in_r[-1, 0, 0], 0.0)
    assert all_close(wrapping_in_r[1, 0, 0], 0.0)
    assert all_close(from_neighbor_l[1, 0, 0], 0.0)
    # the source is on the rhs of the domain, so we expect to see wrapping to the lhs
    # and not to the rhs
    assert all_close(wrapping_in_l[1, 0, 0], 0.0)  # no wrapping to the rhs because the source is on the rhs
    assert not all_close(wrapping_in_l[-1, 0, 0], 0.0)
    assert not all_close(from_neighbor_r[-1, 0, 0], 0.0)

    # after applying the correction, the first n_boundary elements
    # of the left domain should be non-zero (wrapping correction)
    # and the first n_boundary elements of the right domain should be non-zero
    total2 = y.gather()
    half = domain.domains[0, 0, 0].full_shape[0]
    assert total2.shape == total.shape
    assert not all_close(total2[:n_boundary], 0)
    assert not all_close(total2[half : half + n_boundary], 0)


@pytest.mark.parametrize("backend", backends)
def test_wrapped_propagator(backend):
    """Tests the inverse propagator L+1 with wrapping corrections

    This test compares the situation of a single large domain to that of a multi-domain.
    If the wrapping and transfer corrections are implemented correctly, the results should be the same
    up to the difference in scaling factor.
    """
    # shape = (128, 100, 93, 1)
    shape = (3 * 32 * 1024, 1, 1)
    boundary_width = 16
    permittivity = random_permittivity(shape, backend)
    domain_single = construct_domain(
        permittivity, n_domains=None, periodic=True, boundary_width=boundary_width, backend=backend
    )
    domain_multi = construct_domain(
        permittivity, n_domains=(3, 1, 1), periodic=True, boundary_width=boundary_width, backend=backend
    )
    y = SparseArray.point(at=(0, 0, 0), shape=shape, backend=backend)

    x: list[NDArray[np.number]] = []
    for domain in [domain_single, domain_multi]:
        # evaluate L+1-B = L + Vscat + wrapping correction for the multi-domain,
        # and L+1-B = L + Vscat for the full domain
        # Note that we need to compensate for scaling squared,
        # because scaling affects both the source and operators L and B
        u = domain.allocate(0.0)
        y.add(u, out=u)
        L1 = domain.allocate(None)
        B = domain.allocate(None)
        domain.inverse_propagator(u, out=L1)  # (L+1) y
        domain.medium(u, out=B)  # (1-V) y
        L1.subtract(B, out=L1)  # (L+V) y
        x.append(L1.gather() / domain.post_scale)

    boundaries = np.asarray(u.boundaries[0])  # type: ignore # checker does not know that the last u is a BlockArray
    # plt.plot(x[0].real.squeeze(), label="single")
    # plt.plot(x[1].real.squeeze(), label="multi")
    # plt.plot(x[0].imag.squeeze(), label="single (imag)")
    # plt.plot(x[1].imag.squeeze(), label="multi (imag)")
    # plt.plot(boundaries, np.zeros_like(boundaries), "o", label="boundary")
    # plt.legend()

    # error at the first non-compensated point should be the maximum error
    pos = boundaries[0] - boundary_width - 1
    atol = np.abs((x[1] - x[0])[pos, 0, 0]) * 1.01
    print(pos)
    print(atol)
    # only compare the corrected parts (the rest is not exactly compensated because of the finite buffer width)
    bw = domain_multi.buffer_widths[0]  # type: ignore # checker does not know that the last domain is a HelmholtzSplit
    bs = shape[0] // 3
    mask = np.zeros_like(x[0], dtype=bool)
    for offset in np.arange(3) * bs:
        mask[offset : offset + bw] = True
        mask[bs + offset - bw : bs + offset] = True
    assert all_close(x[0] * mask, x[1] * mask, atol=atol)
    # all_close(x[1]-x[0], mask*20, plot=True)
