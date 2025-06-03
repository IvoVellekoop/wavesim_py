from pathlib import Path

import pytest

import numpy as np
from scipy.io import loadmat
from scipy.signal.windows import gaussian, tukey

from wavesim.engine import Array, BlockArray, CupyArray, NumpyArray, SparseArray
from wavesim.utilities import add_absorbing_boundaries, create_sphere
from wavesim.maxwelldomain import BasicMaxwellSolver
from wavesim.iteration import preconditioned_richardson
from . import relative_error_check

"""Tests to compare the results of wavesim_py Maxwell with that of wavesim (MATLAB)"""
script_dir = Path(__file__).parent
data_file_path = script_dir.parent / "examples" / "matlab_results.mat"
reference_data = loadmat(str(data_file_path))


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
    refractive_index, x_r, y_r, z_r = create_sphere(n_size, pixel_size, sphere_radius, sphere_index, bg_index)
    permittivity = CupyArray(refractive_index ** 2, dtype=np.complex64)
    permittivity = add_absorbing_boundaries(permittivity, boundary_widths, strength=1.0)

    # Define source
    # calculate source prefactor
    k = bg_index * 2 * np.pi / wavelength
    prefactor = 2 * k / (1.0j * pixel_size)

    # Linearly-polarized apodized plane wave
    # (filter edges to reduce diffraction and the source extends into the absorbing boundaries)
    src0 = tukey(n_size[0], 0.5).reshape((1, -1, 1, 1))
    src1 = tukey(n_size[1], 0.5).reshape((1, 1, -1, 1))
    source_amplitude = factory(prefactor * np.exp(1.0j * k * z_r[0, 0, 0]) * src0 * src1, dtype=np.complex64)

    # x-polarization, located at z=0
    source = SparseArray(source_amplitude, at=np.append(0, boundary_widths[:, 0]), shape=(3, *permittivity.shape))

    if n_domains is not None:
        permittivity = BlockArray(permittivity, n_domains=n_domains, factories=factory)
    domain = BasicMaxwellSolver(
        permittivity=permittivity,
        pixel_size=pixel_size,
        wavelength=wavelength,
    )

    threshold = 1e-16
    u_sphere = preconditioned_richardson(domain, source, threshold=threshold)[0]
    roi = [slice(boundary_widths[i][0], -boundary_widths[i][1]) for i in range(3)]
    u_sphere = u_sphere[:, *roi]

    # Run similar simulation, but without the medium (to get the background field)
    permittivity_bg = bg_index * np.ones(n_size, dtype=np.complex64)
    permittivity_bg = add_absorbing_boundaries(NumpyArray(permittivity_bg**2), boundary_widths, strength=1.0)
    permittivity_bg = factory(permittivity_bg, dtype=np.complex64)

    domain2 = BasicMaxwellSolver(
        permittivity=permittivity_bg,
        #        periodic=periodic,
        pixel_size=pixel_size,
        wavelength=wavelength,
        #        boundary_width=boundary_width,
    )
    u_bg = preconditioned_richardson(domain2, source, threshold=threshold)[0]
    u_bg = u_bg[:, *roi]

    u_computed = u_sphere - u_bg

    # load results from matlab wavesim for comparison and validation
    u_ref = np.squeeze(reference_data["maxwell_mie"])
    u_ref = np.moveaxis(u_ref, -1, 0)

    assert relative_error_check(u_computed, u_ref)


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
    sim_size = np.array([16, 32])  # Simulation size in micrometers
    pixel_size = wavelength / 8  # Pixel size in wavelength units
    n_size = sim_size * wavelength / pixel_size  # Size of the simulation domain in pixels
    n_size = tuple(n_size.astype(int)) + (1,)  # Add 3rd dimension for z-axis
    boundary_wavelengths = 4  # Boundary width in wavelengths
    boundary_width = int(boundary_wavelengths * wavelength / pixel_size)  # Boundary width in pixels

    epsilon1 = 1.0
    epsilon2 = 2.0**2  # todo: check if refractive index is really this high
    permittivity = np.ones(n_size, dtype=np.complex64) * epsilon1  # medium 1
    permittivity[n_size[0] // 2 :, ...] = epsilon2  # medium 2

    boundary_widths = np.full((len(n_size), 2), boundary_width, dtype=np.int32)
    boundary_widths[np.array(periodic)] = 0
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
    source_amplitude = factory(
        np.concatenate((gaussian(m, std) * np.exp(1j * kx * x[:m]), np.zeros(m))).reshape(1, 1, -1, 1),
        dtype=np.complex64,
    )
    # x-polarization, located at z=0
    source = SparseArray(source_amplitude, at=np.append(0, boundary_widths[:, 0]),
                         shape=(3, *permittivity.shape), dtype=np.complex64)

    if n_domains is not None:
        permittivity = BlockArray(permittivity, n_domains=n_domains, factories=factory)
    domain = BasicMaxwellSolver(
        permittivity=permittivity,
        pixel_size=pixel_size,
        wavelength=wavelength,
    )

    u_computed = preconditioned_richardson(domain, source)[0]
    roi = (slice(boundary_widths[i][0], u_computed.shape[i+1] - boundary_widths[i][1]) for i in range(3))
    u_computed = u_computed[:, *roi].squeeze()

    # load dictionary of results from matlab wavesim/anysim for comparison and validation
    u_ref = np.squeeze(reference_data["maxwell_2d"])
    u_ref = np.moveaxis(u_ref, -1, 0)

    assert relative_error_check(u_computed, u_ref)
