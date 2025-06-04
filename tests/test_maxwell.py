from pathlib import Path

import pytest

import numpy as np
from scipy.io import loadmat
from scipy.signal.windows import gaussian, tukey

from wavesim.engine import Array, BlockArray, CupyArray, NumpyArray, SparseArray, slices_to_pos
from wavesim.utilities import add_absorbing_boundaries, create_sphere
from wavesim.maxwelldomain import Maxwell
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
    threshold = 1e-6  # 1e-16
    n_size = (60, 40, 30)
    sphere_radius = 1.0
    sphere_epsilon = 1.2**2
    bg_epsilon = 1**2
    factory = CupyArray  # NumpyArray for CPU, CupyArray for GPU acceleration

    # generate a refractive index map
    boundary_width = int(boundary_wavelengths * wavelength / pixel_size)  # width of the boundary in pixels
    permittivity, x_r, y_r, z_r = create_sphere(n_size, pixel_size, sphere_radius, sphere_epsilon, bg_epsilon)
    permittivity = factory(permittivity, dtype=np.complex64)
    permittivity, roi = add_absorbing_boundaries(permittivity, boundary_width, strength=1.0, periodic=periodic)

    # Define source
    # calculate source prefactor
    k = np.sqrt(bg_epsilon) * 2 * np.pi / wavelength
    prefactor = 2 * k / (1.0j * pixel_size)

    # Linearly-polarized apodized plane wave
    # (filter edges to reduce diffraction and the source extends into the absorbing boundaries)
    src0 = tukey(n_size[0], 0.5).reshape((1, -1, 1, 1))
    src1 = tukey(n_size[1], 0.5).reshape((1, 1, -1, 1))
    source_amplitude = factory(prefactor * np.exp(1.0j * k * z_r[0, 0, 0]) * src0 * src1, dtype=np.complex64)

    # x-polarization, located at z=0
    source = SparseArray(
        source_amplitude, at=(0, roi[0].start, roi[1].start, roi[2].start), shape=(3, *permittivity.shape)
    )

    if n_domains is not None:
        permittivity = BlockArray(permittivity, n_domains=n_domains, factories=factory)
    domain = Maxwell(
        permittivity=permittivity,
        periodic=periodic,
        pixel_size=pixel_size,
        wavelength=wavelength,
    )

    u_sphere = preconditioned_richardson(domain, source, threshold=threshold)[0][:, *roi]

    # Run similar simulation, but without the medium (to get the background field)
    permittivity_bg = factory(bg_epsilon, shape=n_size, dtype=np.complex64)
    permittivity_bg, roi = add_absorbing_boundaries(permittivity_bg, boundary_width, strength=1.0, periodic=periodic)

    domain2 = Maxwell(
        permittivity=permittivity_bg,
        periodic=periodic,
        pixel_size=pixel_size,
        wavelength=wavelength,
    )
    u_bg = preconditioned_richardson(domain2, source, threshold=threshold)[0][:, *roi]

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
    """Test for Maxwell's equations for 2D propagation. Compare with reference solution (matlab repo result).

    todo: compare to analytical solution for 2D plane wave propagation:
     - Compare angle of reflection and refraction
     - Compare amplitude of reflected and refracted wave (energy conservation)
     - Compare phase of reflected and refracted wave
     - For more accurate results, use ifft to get result for true Gaussian wave
     - Check if the matlab result is correct, is energy conserved?
    """
    # simulation parameters
    wavelength = 1.0  # Wavelength in micrometers (μm)
    periodic = (False, False, True)
    sim_size = np.array([16, 32])  # Simulation size in micrometers
    pixel_size = wavelength / 8  # Pixel size in wavelength units
    boundary_wavelengths = 4  # Boundary width in wavelengths
    factory = CupyArray  # NumpyArray for CPU, CupyArray for GPU acceleration

    # generate a refractive index map
    epsilon1 = 1.0
    epsilon2 = 2.0**2  # todo: check if refractive index is really this high
    n_size = sim_size * wavelength / pixel_size  # Size of the simulation domain in pixels
    n_size = tuple(n_size.astype(int)) + (1,)  # Add 3rd dimension for z-axis
    permittivity = np.full(n_size, epsilon1, dtype=np.complex64)  # medium 1
    permittivity[n_size[0] // 2 :, ...] = epsilon2  # medium 2

    boundary_width = int(boundary_wavelengths * wavelength / pixel_size)  # Boundary width in pixels
    permittivity, roi = add_absorbing_boundaries(factory(permittivity), boundary_width, strength=1.0, periodic=periodic)

    # define plane wave source with Gaussian intensity profile with incident angle theta
    theta = np.pi / 4  # angle of plane wave
    m = n_size[1] // 2  # center of the source
    a = 3  # todo: why this factor?
    std = (m - 1) / (2 * a)

    # create source object
    kx = 2 * np.pi / wavelength * np.sin(theta)
    x = np.arange(1, n_size[1] + 1) * pixel_size
    source_amplitude = factory(
        np.concatenate((gaussian(m, std) * np.exp(1j * kx * x[:m]), np.zeros(m))).reshape(1, 1, -1, 1),
        dtype=np.complex64,
    )
    # y-polarization, located at y=0
    # todo: that this is not a correct source since the polarization is not perpendicular to the propagation direction!
    source = SparseArray(
        source_amplitude,
        at=(1, roi[0].start, roi[1].start, roi[2].start),
        shape=(3, *permittivity.shape),
        dtype=np.complex64,
    )

    if n_domains is not None:
        permittivity = BlockArray(permittivity, n_domains=n_domains, factories=factory)
    domain = Maxwell(
        permittivity=permittivity,
        pixel_size=pixel_size,
        wavelength=wavelength,
    )

    u_computed = preconditioned_richardson(domain, source)[0][:, *roi].squeeze()

    # load dictionary of results from matlab wavesim/anysim for comparison and validation
    u_ref = np.squeeze(reference_data["maxwell_2d"])
    u_ref = np.moveaxis(u_ref, -1, 0)
    u_ref = u_ref[(1, 0, 2), ...]

    assert relative_error_check(u_computed, u_ref)
