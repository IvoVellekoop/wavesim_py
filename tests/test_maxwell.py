import pytest

import numpy as np
from scipy.io import loadmat
from scipy.signal.windows import gaussian, tukey

from wavesim.engine import Array, BlockArray, CupyArray, NumpyArray, SparseArray
from wavesim.utilities import add_absorbing_boundaries, create_sphere
from wavesim.maxwelldomain import BasicMaxwellDomain
from wavesim.iteration import preconditioned_richardson
from tests import relative_error

"""Tests to compare the results of wavesim_py Maxwell with that of wavesim (MATLAB)"""


@pytest.mark.parametrize(
    "n_domains",
    [
        None,  # periodic boundaries, wrapped field.
        (1, 1, 1),  # wrapping correction (here and beyond)
        (2, 1, 1),
        (3, 1, 1),
        (1, 2, 1),
        (1, 3, 1),
        (1, 1, 2),
        (2, 2, 1),
        (2, 1, 2),
        (1, 2, 2),
        (2, 2, 2),
        (3, 2, 1),
        (3, 1, 2),
        (1, 3, 2),
        (1, 2, 3),
    ],
)
def test_maxwell_mie(n_domains):
    """Test for Maxwell's equations for Mie scattering. Compare with reference solution (matlab repo result)."""
    wavelength = 1.0  # Wavelength in micrometers (um)
    periodic = (False, False, False)
    pixel_size = wavelength / 5  # Pixel size in wavelength units
    boundary_wavelengths = 5  # Boundary width in wavelengths
    boundary_width = int(boundary_wavelengths * wavelength / pixel_size)  # width of the boundary in pixels
    boundary_widths = np.full((3, 2), boundary_width, dtype=np.int32)
    boundary_widths[np.array(periodic)] = 0

    n_size = (60, 40, 30)
    sphere_radius = 1
    sphere_index = 1.2
    bg_index = 1

    # generate a refractive index map
    permittivity, x_r, y_r, z_r = create_sphere(n_size, pixel_size, sphere_radius, sphere_index, bg_index)
    # permittivity = permittivity[..., None]  # Add dimension for polarization
    permittivity = add_absorbing_boundaries(NumpyArray(permittivity**2), boundary_widths, strength=1.0)
    factory = CupyArray  # NumpyArray for CPU, CupyArray for GPU acceleration
    permittivity = factory(permittivity)

    # n_size += (3,)  # Add 4th dimension for polarization

    # Define source
    # calculate source prefactor
    k = bg_index * 2 * np.pi / wavelength
    prefactor = 1.0j * pixel_size / (2 * k)

    # Linearly-polarized apodized plane wave
    # (filter edges to reduce diffraction and the source extends into the absorbing boundaries) -- this requires that sx and sy are based on permittivity.shape and not n_size
    sx = n_size[0]
    sy = n_size[1]
    srcx = np.reshape(tukey(sx, 0.5), (1, sx, 1))
    srcy = np.reshape(tukey(sy, 0.5), (sy, 1, 1))
    source_amplitude = np.squeeze(1 / prefactor * np.exp(1.0j * k * z_r[0, 0, 0]) * srcx * srcy).T
    data = np.zeros((*n_size, 3), dtype=np.complex64)
    p = 0  # x-polarization
    data[..., 0, p] = source_amplitude
    # data = np.pad(data[..., None], ((0, 0), (0, 0), (0, n_size[2] - 1)))  # Add padding to match n_size
    data = factory(data, dtype=np.complex64)
    source = SparseArray(
        data, at=np.append(boundary_widths[:, 0], 0), shape=(*permittivity.shape, 3), dtype=np.complex64
    )

    if n_domains is not None:
        permittivity = BlockArray(permittivity, n_domains=n_domains, factories=factory)
    domain = MaxwellDomain(
        permittivity=permittivity,
        periodic=periodic,
        pixel_size=pixel_size,
        wavelength=wavelength,
        boundary_width=boundary_width,
    )

    u_sphere = preconditioned_richardson(domain, source)[0]
    roi = (slice(boundary_widths[i][0], u_computed.shape[i] - boundary_widths[i][1]) for i in range(3))
    u_sphere = u_sphere[*roi].squeeze()

    # Run similar simulation, but without the medium (to get the background field)
    permittivity_bg = bg_index * np.ones(n_size, dtype=np.complex64)
    # permittivity_bg = permittivity_bg[..., None]  # Add dimension for polarization
    permittivity_bg = add_absorbing_boundaries(NumpyArray(permittivity_bg**2), boundary_widths, strength=1.0)
    permittivity_bg = factory(permittivity_bg)

    domain2 = MaxwellDomain(
        permittivity=permittivity_bg,
        periodic=periodic,
        pixel_size=pixel_size,
        wavelength=wavelength,
        boundary_width=boundary_width,
    )
    u_bg = preconditioned_richardson(domain2, source)[0]
    u_bg = u_bg[*roi].squeeze()

    u_computed = u_sphere - u_bg

    # load results from matlab wavesim for comparison and validation
    u_ref = np.squeeze(loadmat("examples/matlab_results.mat")["maxwell_mie"])[..., 0]

    re = relative_error(u_computed, u_ref)
    print(f"Relative error: {re:.2e}")
    threshold = 1.0e-3
    assert re < threshold, f"Relative error {re} higher than {threshold}"


@pytest.mark.parametrize(
    "n_domains",
    [
        None,  # periodic boundaries, wrapped field.
        (1, 1, 1),  # wrapping correction (here and beyond)
        (2, 1, 1),
        (3, 1, 1),
        (1, 2, 1),
        (1, 3, 1),
        (2, 2, 1),
        (3, 2, 1),
        (3, 3, 1),
    ],
)
def test_maxwell_2d(n_domains):
    """Test for Maxwell's equations for 2D propagation. Compare with reference solution (matlab repo result)."""
    # generate a refractive index map
    wavelength = 1.0  # Wavelength in micrometers (um)
    periodic = (False, False, True)
    pixel_size = wavelength / 8  # Pixel size in wavelength units
    boundary_wavelengths = 4  # Boundary width in wavelengths
    boundary_width = int(boundary_wavelengths * wavelength / pixel_size)  # Boundary width in pixels
    boundary_widths = np.full((3, 2), boundary_width, dtype=np.int32)
    boundary_widths[np.array(periodic)] = 0

    # Size of the simulation domain
    sim_size = np.array([16, 32])  # Simulation size in micrometers
    n_size = sim_size * wavelength / pixel_size  # Size of the simulation domain in pixels
    n_size = tuple(n_size.astype(int)) + (1,)  # Add 3rd dimension for z-axis

    n1 = 1
    n2 = 2
    permittivity = np.ones((n_size[0] // 2, n_size[1]), dtype=np.complex64)
    permittivity = np.concatenate((n1 * permittivity, n2 * permittivity), axis=0)
    permittivity = permittivity[..., None]  # Add dimension for z-axis

    permittivity = add_absorbing_boundaries(NumpyArray(permittivity**2), boundary_widths, strength=1.0)
    factory = CupyArray  # NumpyArray for CPU, CupyArray for GPU acceleration
    permittivity = factory(permittivity)

    # define plane wave source with Gaussian intensity profile with incident angle theta
    # properties
    theta = np.pi / 4  # angle of plane wave
    kx = 2 * np.pi / wavelength * np.sin(theta)
    x = np.arange(1, n_size[1] + 1) * pixel_size

    # create source object
    m = n_size[1] // 2
    a = 3
    std = (m - 1) / (2 * a)
    source_amplitude = np.concatenate((gaussian(m, std) * np.exp(1j * kx * x[:m]), np.zeros(m)))
    data = np.zeros((*n_size, 3), dtype=np.complex64)
    p = 0  # x-polarization
    data[0, :, 0, p] = source_amplitude
    data = factory(data, dtype=np.complex64)
    source = SparseArray(
        data, at=np.append(boundary_widths[:, 0], 0), shape=(*permittivity.shape, 3), dtype=np.complex64
    )

    if n_domains is not None:
        permittivity = BlockArray(permittivity, n_domains=n_domains, factories=factory)
    domain = MaxwellDomain(
        permittivity=permittivity,
        periodic=periodic,
        pixel_size=pixel_size,
        wavelength=wavelength,
        boundary_width=boundary_width,
    )

    u_computed = preconditioned_richardson(domain, source)[0]
    roi = (slice(boundary_widths[i][0], u_computed.shape[i] - boundary_widths[i][1]) for i in range(3))
    u_computed = u_computed[*roi].squeeze()

    # load dictionary of results from matlab wavesim/anysim for comparison and validation
    u_ref = np.squeeze(loadmat("examples/matlab_results.mat")["maxwell_2d"])[:, :, 0]

    re = relative_error(u_computed, u_ref)
    print(f"Relative error: {re:.2e}")
    threshold = 1.0e-3
    assert re < threshold, f"Relative error higher than {threshold}"
