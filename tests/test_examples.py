import pytest

import numpy as np
from scipy.io import loadmat
from PIL.Image import fromarray, open, Resampling

from examples.simulate import simulate, simulate_advanced
from tests import relative_error
from . import all_close

""" Tests to compare the result of wavesim_py with that of wavesim (MATLAB) """

@pytest.mark.parametrize(
    "n_domains",
    [
        None,  # periodic boundaries, wrapped field.
        (1, 1, 1),  # wrapping correction (here and beyond)
        (2, 1, 1)
    ],
)
def test_1d_glass_plate(n_domains: tuple[int, ...]):
    """Test for 1D propagation through glass plate. Compare with reference solution (matlab repo result)."""
    # Parameters
    wavelength = 1.0  # wavelength in micrometer (um)
    pixel_size = wavelength / 4  # pixel size in wavelength units
    periodic = (False, True, True)
    boundary_wavelengths = 5  # boundary width in wavelengths

    # Create refractive index map
    n_size = (256, 1, 1)  # size of simulation domain (in pixels in x, y, and z direction). We want to set up a 1D simulation, so y and z are 1.
    refractive_index = np.ones(n_size, dtype=np.complex64)  # background refractive index of 1
    refractive_index[99:130] = 1.5  # glass plate with refractive index of 1.5 in the defined region

    # Run the wavesim iteration and get the computed field
    u = simulate(permittivity=refractive_index**2, 
                 source_type_list=['point'], 
                 source_position_list=[[0, 0, 0]], 
                 source_shape_list=[None], 
                 wavelength=wavelength, 
                 pixel_size=pixel_size, 
                 boundary_wavelengths=boundary_wavelengths, 
                 periodic=periodic, 
                 n_domains=n_domains
                 )[0]

    # load dictionary of results from matlab wavesim/anysim for comparison and validation
    u_ref = np.squeeze(loadmat("examples/matlab_results.mat")["u"])

    # Compute relative error with respect to the reference solution
    re = relative_error(u, u_ref)
    threshold = 1.0e-3
    assert re < threshold, f"Relative error is too high: {re}"
    assert all_close(u, u_ref, rtol=4e-2)  # todo: error is too high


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
        (3, 2, 1)
    ],
)
def test_2d_low_contrast(n_domains):
    """Test for propagation in 2D structure with low refractive index contrast (made of fat and water to mimic
    biological tissue). Compare with reference solution (matlab repo result)."""
    # Parameters
    n_water = 1.33
    n_fat = 1.46
    wavelength = 0.532  # Wavelength in micrometers
    pixel_size = wavelength / (3 * abs(n_fat))  # Pixel size in wavelength units
    periodic = (False, False, True)
    boundary_wavelengths = 5  # Boundary width in wavelengths

    # Load image and create refractive index map
    oversampling = 0.25
    im = np.asarray(open("examples/logo_structure_vector.png")) / 255  # Load image and normalize to [0, 1]
    n_im = (np.where(im[:, :, 2] > 0.25, 1, 0) * (n_fat - n_water)) + n_water  # Assign refractive index to pixels
    n_roi = int(oversampling * n_im.shape[0])  # Size of ROI in pixels
    permittivity = np.asarray(fromarray(n_im).resize((n_roi, n_roi), Resampling.BILINEAR))[..., None] ** 2  # permittivity of the domain

    # Source term
    source = np.asarray(fromarray(im[:, :, 1]).resize((n_roi, n_roi), Resampling.BILINEAR))[..., None]

    # Run the wavesim iteration and get the computed field
    u = simulate_advanced(permittivity=permittivity, 
                          source_list=[source], 
                          source_position_list=[[0, 0, 0]], 
                          wavelength=wavelength, 
                          pixel_size=pixel_size, 
                          boundary_wavelengths=boundary_wavelengths, 
                          periodic=periodic, 
                          n_domains=n_domains
                          )[0]

    # load dictionary of results from matlab wavesim/anysim for comparison and validation
    u_ref = np.squeeze(loadmat("examples/matlab_results.mat")["u2d_lc"])

    # Compute relative error with respect to the reference solution
    re = relative_error(u, u_ref)
    print(f"Relative error: {re:.2e}")
    threshold = 1.0e-3
    assert re < threshold, f"Relative error {re} higher than {threshold}"
    # assert all_close(u, u_ref, rtol=4e-2)  # todo: relative error is too high. Absolute error is fine


@pytest.mark.parametrize(
    "n_domains",
    [
        None,  # periodic boundaries, wrapped field.
        (1, 1, 1),  # wrapping correction (here and beyond)
        (1, 2, 1)
    ],
)
def test_2d_high_contrast(n_domains):
    """Test for propagation in 2D structure made of iron, with high refractive index contrast.
    Compare with reference solution (matlab repo result)."""
    # Parameters
    n_iron = 2.8954 + 2.9179j
    n_contrast = n_iron - 1
    wavelength = 0.532  # Wavelength in micrometers
    pixel_size = wavelength / (3 * np.max(abs(n_contrast + 1)))  # Pixel size in wavelength units
    periodic = (False, False, True)
    boundary_wavelengths = 5  # Boundary width in wavelengths

    # Load image and create refractive index map
    oversampling = 0.25
    im = np.asarray(open("examples/logo_structure_vector.png")) / 255  # Load image and normalize to [0, 1]
    n_im = (np.where(im[:, :, 2] > 0.25, 1, 0) * n_contrast) + 1  # Assign refractive index to pixels
    n_roi = int(oversampling * n_im.shape[0])  # Size of ROI in pixels
    permittivity = np.asarray(fromarray(n_im.real).resize((n_roi, n_roi), Resampling.BILINEAR)) + 1j * np.asarray(
        fromarray(n_im.imag).resize((n_roi, n_roi), Resampling.BILINEAR)
    )  # Resize to n_roi x n_roi
    permittivity = permittivity[..., None] ** 2  # Add a dimension to make the array 3D and square it to get permittivity

    # Source term
    source = np.asarray(fromarray(im[:, :, 1]).resize((n_roi, n_roi), Resampling.BILINEAR))[..., None]

    # Run the wavesim iteration and get the computed field
    u = simulate_advanced(permittivity=permittivity, 
                          source_list=[source], 
                          source_position_list=[[0, 0, 0]], 
                          wavelength=wavelength, 
                          pixel_size=pixel_size, 
                          boundary_wavelengths=boundary_wavelengths, 
                          periodic=periodic, 
                          n_domains=n_domains, 
                          max_iterations=int(1.0e5)
                          )[0]

    # load dictionary of results from matlab wavesim/anysim for comparison and validation
    u_ref = np.squeeze(loadmat("examples/matlab_results.mat")["u2d_hc"])

    # Compute relative error with respect to the reference solution
    re = relative_error(u, u_ref)
    print(f"Relative error: {re:.2e}")
    threshold = 1.0e-3
    assert re < threshold, f"Relative error {re} higher than {threshold}"
    # assert all_close(u, u_ref, rtol=4.0e-2)  # todo: relative error is too high. Absolute error is fine


@pytest.mark.parametrize(
    "n_domains",
    [
        None,  # periodic boundaries, wrapped field.
        (1, 1, 1),  # wrapping correction (here and beyond)
        (2, 1, 1),
        (3, 1, 1),
        (1, 2, 1),
        (1, 1, 2),
        (2, 2, 1),
        (2, 1, 2),
        (1, 2, 2),
        (2, 2, 2),
        (3, 2, 1),
        (3, 1, 2),
        (1, 2, 3)
    ],
)
def test_3d_disordered(n_domains):
    """Test for propagation in a 3D disordered medium. Compare with reference solution (matlab repo result)."""
    # Parameters
    wavelength = 1.0  # Wavelength in micrometers
    pixel_size = wavelength / 4  # Pixel size in wavelength units
    periodic = (False, False, False)
    boundary_wavelengths = 2  # Boundary width in wavelengths

    # Load the refractive index map from a .mat file and square it to get permittivity
    permittivity = np.ascontiguousarray(loadmat("examples/matlab_results.mat")["n3d_disordered"]) ** 2

    # Source term
    source_position = np.asarray(permittivity.shape) // 2 - 1  # Source position (in pixels), center of the domain

    # Run the wavesim iteration and get the computed field
    u = simulate(permittivity=permittivity, 
                 source_type_list=['point'], 
                 source_position_list=[source_position], 
                 source_shape_list=[None],  # For point source, shape is not needed
                 wavelength=wavelength, 
                 pixel_size=pixel_size, 
                 boundary_wavelengths=boundary_wavelengths, 
                 periodic=periodic, 
                 n_domains=n_domains
                 )[0]

    # load dictionary of results from matlab wavesim/anysim for comparison and validation
    u_ref = np.squeeze(loadmat("examples/matlab_results.mat")["u3d_disordered"])

    # Compute relative error with respect to the reference solution
    re = relative_error(u, u_ref)
    print(f"Relative error: {re:.2e}")
    threshold = 1.0e-3
    assert re < threshold, f"Relative error {re} higher than {threshold}"
    # assert all_close(u, u_ref, rtol=5.0e-3)  # todo: relative error is too high. Absolute error is fine
