from pathlib import Path

import pytest

import numpy as np
from scipy.io import loadmat
from scipy.signal.windows import gaussian, tukey

from wavesim.engine import CupyArray, NumpyArray, SparseArray
from wavesim.engine.index_utils import roi_start
from wavesim.utilities import add_absorbing_boundaries, create_sphere
from wavesim.maxwelldomain import Maxwell
from wavesim.iteration import preconditioned_richardson
from . import relative_error_check

"""Tests to compare the results of wavesim_py Maxwell with that of wavesim (MATLAB)"""
script_dir = Path(__file__).parent
data_file_path = script_dir.parent / "examples" / "matlab_results.mat"
reference_data = loadmat(str(data_file_path))

def test_maxwell_mie():
    """Test for Maxwell's equations for Mie scattering. Compare with reference solution (matlab repo result)."""
    wavelength = 1.0  # Wavelength in micrometers (um)
    pixel_size = wavelength / 5  # Pixel size in wavelength units
    periodic = (False, False, False)
    boundary_wavelengths = 4  # Boundary width in wavelengths
    boundary_width = int(boundary_wavelengths * wavelength / pixel_size)  # width of the boundary in pixels
    n_size = (120, 120, 120)  # Size of the simulation domain in pixels
    factory = CupyArray  # NumpyArray for CPU, CupyArray for GPU acceleration

    # Generate a refractive index map
    sphere_radius = 6.0
    sphere_epsilon = 1.2**2  # Permittivity of the sphere
    bg_epsilon = 1**2  # Permittivity of the background
    permittivity, x_r, y_r, z_r = create_sphere(n_size, pixel_size, sphere_radius, sphere_epsilon, bg_epsilon)
    permittivity = factory(permittivity, dtype=np.complex64)
    permittivity, roi = add_absorbing_boundaries(permittivity, boundary_width, strength=1.0, periodic=periodic)

    # Source term
    # calculate source prefactor
    k = np.sqrt(bg_epsilon) * 2 * np.pi / wavelength
    prefactor = 2 * k / (1.0j * pixel_size)

    # Linearly-polarized apodized plane wave
    # (filter edges to reduce diffraction and the source extends into the absorbing boundaries)
    src0 = tukey(n_size[0], 0.5).reshape((1, -1, 1, 1))
    src1 = tukey(n_size[1], 0.5).reshape((1, 1, -1, 1))
    source_amplitude = factory(prefactor * np.exp(1.0j * k * z_r[0, 0, 0]) * src0 * src1, dtype=np.complex64)
    source = SparseArray(
        source_amplitude, 
        at=(1, *roi_start(roi)),  # 1 for y-polarization
        shape=(3, *permittivity.shape), 
        dtype=np.complex64
    )

    domain = Maxwell(
        permittivity=permittivity,
        pixel_size=pixel_size,
        wavelength=wavelength,
    )

    u_sphere = preconditioned_richardson(domain, source)[0][:, *roi]

    # Run similar simulation, but without the medium (to get the background field)
    permittivity_bg = factory(bg_epsilon, shape=n_size, dtype=np.complex64)
    permittivity_bg, roi = add_absorbing_boundaries(permittivity_bg, boundary_width, strength=1.0, periodic=periodic)

    domain2 = Maxwell(
        permittivity=permittivity_bg,
        pixel_size=pixel_size,
        wavelength=wavelength,
    )
    u_bg = preconditioned_richardson(domain2, source)[0][:, *roi]

    u = (u_sphere - u_bg)[1, n_size[0]//2, ...]  # 2D section to compare with analytical solution

    # load results from matlab wavesim for comparison and validation
    u_ref = np.squeeze(reference_data["maxwell_mie"])

    assert relative_error_check(u, u_ref, threshold=2.e-2)  # In this simulation, the maximum accuracy is limited by the discretization of the Mie sphere, and can be further improved by performing the simulation on a finer grid. (Osnabrugge et al., 2021)


@pytest.mark.parametrize(
    "factory",
    [
        NumpyArray,  # CPU acceleration
        CupyArray  # GPU acceleration
    ],
)
def test_maxwell_2d(factory):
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
    pixel_size = wavelength / 8  # Pixel size in wavelength units
    periodic = (False, False, True)
    boundary_wavelengths = 4  # Boundary width in wavelengths
    boundary_width = int(boundary_wavelengths * wavelength / pixel_size)  # Boundary width in pixels

    # Size of the simulation domain
    sim_size = np.array([16, 32])  # Simulation size in micrometers
    n_size = sim_size * wavelength / pixel_size  # Size of the simulation domain in pixels
    n_size = tuple(n_size.astype(int)) + (1,)  # Add 3rd dimension for z-axis

    # Generate a refractive index map
    epsilon1 = 1.0
    epsilon2 = 2.0**2
    permittivity = np.full(n_size, epsilon1, dtype=np.complex64)  # medium 1
    permittivity[n_size[0] // 2 :, ...] = epsilon2  # medium 2
    permittivity, roi = add_absorbing_boundaries(factory(permittivity), boundary_width, strength=1.0, periodic=periodic)

    # Source term
    # define plane wave source with Gaussian intensity profile with incident angle theta
    m = n_size[1] // 2  # number of points in the Gaussian window
    alpha = 3  # Width factor in MATLAB gausswin
    # gausswin(m, alpha) from MATLAB gives the same output as gaussian(m, std) from scipy.signal.windows
    std = (m - 1) / (2 * alpha)  # Standard deviation, sigma

    theta = np.pi / 4  # angle of plane wave
    kx = 2 * np.pi / wavelength * np.sin(theta)
    x = np.arange(1, n_size[1] + 1) * pixel_size

    source_amplitude = factory(
        np.concatenate((gaussian(m, std) * np.exp(1j * kx * x[:m]), np.zeros(m))).reshape(1, 1, -1, 1),
        dtype=np.complex64,
    )

    source = SparseArray(
        source_amplitude,
        at=(2, *roi_start(roi)),  # 2 for z-polarization
        shape=(3, *permittivity.shape),
        dtype=np.complex64,
    )

    domain = Maxwell(
        permittivity=permittivity,
        pixel_size=pixel_size,
        wavelength=wavelength,
    )

    u = preconditioned_richardson(domain, source)[0][:, *roi].squeeze()

    # load dictionary of results from matlab wavesim/anysim for comparison and validation
    u_ref = np.squeeze(reference_data["maxwell_2d"])
    u_ref = np.moveaxis(u_ref, -1, 0)  # polarization is in the last axis in MATLAB
    u_ref = u_ref[(1, 0, 2), ...]  # x and y polarization are switched in MATLAB

    assert relative_error_check(u, u_ref)
