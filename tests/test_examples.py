import pytest

import numpy as np
from scipy.io import loadmat

from wavesim.engine import BlockArray, CupyArray, NumpyArray, SparseArray
from wavesim.utilities import add_absorbing_boundaries
from wavesim.helmholtzdomain import HelmholtzDomain
from wavesim.iteration import preconditioned_richardson
from tests import relative_error
from . import all_close

""" Tests to compare the result of wavesim_py with that of wavesim (MATLAB) """

@pytest.mark.parametrize(
    "n_domains",
    [
        None,  # periodic boundaries, wrapped field.
        (1, 1, 1),  # wrapping correction (here and beyond)
        (2, 1, 1),
        (3, 1, 1),
    ],
)
def test_1d_glass_plate(n_domains: tuple[int, ...]):
    """Test for 1D propagation through glass plate. Compare with reference solution (matlab repo result)."""
    wavelength = 1.0  # wavelength in micrometer (um)
    periodic = (False, True, True)
    pixel_size = wavelength / 4  # pixel size in wavelength units
    n_size = (256, 1, 1)  # size of simulation domain (in pixels in x, y, and z direction)
    boundary_width = 40  # width of the boundary in pixels
    boundary_widths = np.full((3, 2), boundary_width, dtype=np.int32)
    boundary_widths[np.array(periodic)] = 0

    permittivity = np.ones(n_size, dtype=np.complex64)  # permittivity of the domain
    permittivity[99:130] = 1.5  # glass plate
    permittivity = add_absorbing_boundaries(NumpyArray(permittivity**2), boundary_widths, strength=1.0)
    factory = CupyArray  # NumpyArray for CPU, CupyArray for GPU acceleration
    permittivity = factory(permittivity)

    # construct source
    source_pos = np.asarray(boundary_widths[:, 0])  # point source at the left boundary
    source = SparseArray.point(at=source_pos, shape=permittivity.shape)

    if n_domains is not None:
        permittivity = BlockArray(permittivity, n_domains=n_domains, factories=factory)
    domain = HelmholtzDomain(permittivity=permittivity, pixel_size=pixel_size, wavelength=wavelength, periodic=periodic)

    u_computed = preconditioned_richardson(domain, source, max_iterations=2000)[0].squeeze()

    # load dictionary of results from matlab wavesim/anysim for comparison and validation
    u_ref = -np.squeeze(loadmat("examples/matlab_results.mat")["u"]) # todo: factor -1
    roi = slice(boundary_width, -boundary_width)
    
    re = relative_error(u_computed[roi], u_ref)
    threshold = 1.0e-3
    assert re < threshold, f"Relative error is too high: {re}"
    assert all_close(u_computed[roi], u_ref, rtol=4e-2)  # todo: error is too high
