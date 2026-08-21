import numpy as np
import pytest

from wavesim.engine.medium import Medium, _find_efficient_splitting, _find_efficient_splitting_nd
from wavesim.utilities.utilities import all_close

from . import backends


@pytest.mark.parametrize("type", ("scalar", "diagonal"))
@pytest.mark.parametrize("backend", backends)
def test_basics(type, backend):
    permittivity = np.arange(70).reshape(10, 7) + 1j
    if type == "diagonal":
        permittivity = np.stack((permittivity, permittivity), axis=-1)
    m = Medium(permittivity=permittivity, backend=backend, pixel_size=0.25, periodic=True, type=type)
    assert m.roi_shape == (10, 7)
    assert m.pixel_size == (0.25, 0.25)
    assert m.periodic == (True, True)
    assert m.element_shape == () if type == "scalar" else (2,)
    assert m.coordinates(0).shape == (10, 1)
    assert m.coordinates(1).shape == (1, 7)
    assert m.coordinates(0)[0] == 0.0
    assert m.coordinates(0)[-1] == 0.25 * (10 - 1)
    assert m.coordinates(1)[0, 0] == 0.0
    assert m.coordinates(1)[0, -1] == 0.25 * (7 - 1)
    assert m.coordinates_f(0).shape == (10, 1)
    assert m.coordinates_f(1).shape == (1, 7)

    ones = m.backend.allocate(1.0, permittivity.shape, is_complex=True)
    assert np.allclose(ones.gather(), np.ones(permittivity.shape))
    m.apply(ones, out=ones)
    assert np.allclose(ones.gather(), permittivity)


def test_padding():
    backend = backends[0]
    permittivity = 0.1 * np.random.rand(10, 7) + 1.0
    boundary_strength = 1.7
    m = Medium(
        permittivity=permittivity,
        backend=backend,
        pixel_size=0.25,
        periodic=False,
        boundary_widths=10,
        boundary_strength=boundary_strength,
    )
    pre_scale, post_scale, shift = m._scale(base_scale=-0.95j)
    assert m.permittivity.shape == (30, 27)  # padded shape

    # check shift/scale
    p0 = (permittivity.real.min() + permittivity.real.max()) / 2
    assert isinstance(shift, complex)
    assert isinstance(post_scale, complex)
    assert pre_scale == 1
    assert all_close(m.permittivity.gather()[m.roi_slices], shift - post_scale * permittivity)

    # outside the roi, the scaled permittivity should taper off to 0 (almost 0?)
    # assert all_close(m.permittivity.gather()[m.roi_slices].imag, permittivity, plot=True)


def test_find_efficient_splitting():
    assert _find_efficient_splitting(31, n_domains=1, flexible=True) == (32,)
    assert _find_efficient_splitting(31, n_domains=2, flexible=False) == (15, 16)
    assert _find_efficient_splitting(1023, n_domains=3, flexible=True) == (350, 350, 350)
    assert _find_efficient_splitting(1023, n_domains=3, flexible=False) == (337, 343, 343)
    assert _find_efficient_splitting(10, n_domains=2, flexible=False) == (5, 5)

    # the _nd version returns split-points (not domain sizes)
    nd_split, padded_shape = _find_efficient_splitting_nd(
        np.array((1023, 191)), n_domains=(3, 2), flexible=(True, False)
    )
    assert nd_split == (
        (350, 700),
        (95,),
    )
    assert padded_shape == (1050, 191)
    nd_split, padded_shape = _find_efficient_splitting_nd((13, 25, 48), (1, 1, 1), (False, False, False))
    assert padded_shape == (13, 25, 48)


# to`do: translate test below
# @pytest.mark.parametrize("backend", backends)
# @pytest.mark.parametrize(
#     "boundary_widths, strength",
#     [
#         (5, 0.5),
#         (((3, 2), (2, 1), (1, 6)), 0.5),
#     ],
# )
# def test_add_absorbing_boundaries(backend, boundary_widths, strength):
#     permittivity = backend.allocate(1, shape=(16, 14, 23))
#     boundary = BoundarySpecs(
#         widths=boundary_widths,
#         padding_function=pad_linear_absorption,
#         strength=strength,
#         flexible_widths=False,  # only for testing. In practice, flexible widths should be used to ensure efficient FFTs
#     )
#     result, roi = pad(permittivity, boundary, backend=backend, is_complex=True)
#     p = result.gather()
#     assert all_close(p[roi], permittivity)
#     assert np.all(p.imag >= 0)
#     # assert np.isclose(p.imag.max(), strength)
#     import matplotlib.pyplot as plt

#     plt.imshow(p[10, :, :].imag)
#     for d in range(p.ndim):
#         # check that the real part increases towards the center
#         # and the imaginary part decreases towards the center
#         b = boundary.widths[d % boundary.ndim]
#         assert np.all(np.diff(p.real[: b[0], 8, 8], axis=0) > 0)
#         assert np.all(np.diff(p.real[-b[1] :, 8, 8], axis=0) < 0)
#         assert np.all(np.diff(p.imag[: b[0], 8, 8], axis=0) < 0)
#         assert np.all(np.diff(p.imag[-b[1] :, 8, 8], axis=0) > 0)
#         p = np.moveaxis(p, 0, -1)
