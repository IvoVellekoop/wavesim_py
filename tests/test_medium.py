import numpy as np
import pytest

from wavesim.engine.medium import Medium
from wavesim.utilities.utilities import all_close

from . import backends


@pytest.mark.parametrize("backend", backends)
def test_basics(backend):
    permittivity = np.arange(70).reshape(10, 7)
    m = Medium(permittivity=permittivity, backend=backend, pixel_size=0.25, periodic=True)
    assert m.roi_shape == (10, 7)
    assert m.pixel_size == (0.25, 0.25)
    assert m.periodic == (True, True)
    assert m.coordinates(0).shape == (10, 1)
    assert m.coordinates(1).shape == (1, 7)
    assert m.coordinates(0)[0] == 0.0
    assert m.coordinates(0)[-1] == 0.25 * (10 - 1)
    assert m.coordinates(1)[0, 0] == 0.0
    assert m.coordinates(1)[0, -1] == 0.25 * (7 - 1)
    assert m.coordinates_f(0).shape == (10, 1)
    assert m.coordinates_f(1).shape == (1, 7)

    ones = m.backend.allocate(1.0, shape=(10, 7), is_complex=True)
    assert np.allclose(ones.gather(), np.ones((10, 7)))
    m.apply(ones, out=ones)
    assert np.allclose(ones.gather(), permittivity)


def test_padding():
    backend = backends[0]
    permittivity = 0.1 * np.random.rand(10, 7) + 1.0
    m = Medium(permittivity=permittivity, backend=backend, pixel_size=0.25, periodic=False, boundary_widths=10)
    m._scale(base_scale=-0.95j, pre_multiplier=1.0)
    assert m.permittivity.shape == (30, 27)  # padded shape

    # check shift/scale
    p0 = (permittivity.real.min() + permittivity.real.max()) / 2
    assert np.isclose(m.shift, 1 - 0.95j * p0)
    assert m.scale == -0.95j  # scale is dominated by the strength of the boundaries
    assert all_close(m.permittivity.gather()[m.roi_slices], m.shift - m.scale * permittivity, plot=True)

    # outside the roi, the scaled permittivity should taper off to 0 (almost 0?)
    # assert all_close(m.permittivity.gather()[m.roi_slices].imag, permittivity, plot=True)
