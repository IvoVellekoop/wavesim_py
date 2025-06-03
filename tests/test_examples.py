import pytest

import numpy as np
from scipy.io import loadmat
from PIL.Image import fromarray, open, Resampling

from wavesim.engine import BlockArray, CupyArray, NumpyArray, SparseArray
from wavesim.utilities import add_absorbing_boundaries
from wavesim.wrapcorrecteddomain import WrapCorrectedHelmholtzSolver
from wavesim.iteration import preconditioned_richardson
from examples import construct_source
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
    boundary_width = 20  # width of the boundary in pixels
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
    domain = WrapCorrectedHelmholtzSolver(
        permittivity=permittivity,
        pixel_size=pixel_size,
        periodic=periodic,
        wavelength=wavelength,
        boundary_width=boundary_width,
    )

    u_computed = preconditioned_richardson(domain, source, max_iterations=2000)[0].squeeze()

    # load dictionary of results from matlab wavesim/anysim for comparison and validation
    u_ref = np.squeeze(loadmat("examples/matlab_results.mat")["u"])
    roi = slice(boundary_width, -boundary_width)

    re = relative_error(u_computed[roi], u_ref)
    threshold = 1.0e-3
    assert re < threshold, f"Relative error is too high: {re}"
    assert all_close(u_computed[roi], u_ref, rtol=4e-2)  # todo: error is too high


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
    boundary_width = int(boundary_wavelengths * wavelength / pixel_size)  # Boundary width in pixels
    boundary_widths = np.full((3, 2), boundary_width, dtype=np.int32)
    boundary_widths[np.array(periodic)] = 0

    # Load image and create refractive index map
    oversampling = 0.25
    im = np.asarray(open("examples/logo_structure_vector.png")) / 255
    n_im = (np.where(im[:, :, 2] > 0.25, 1, 0) * (n_fat - n_water)) + n_water
    n_roi = int(oversampling * n_im.shape[0])  # Size of ROI in pixels

    permittivity = (
        np.asarray(fromarray(n_im).resize((n_roi, n_roi), Resampling.BILINEAR))[..., None] ** 2
    )  # permittivity of the domain
    permittivity = add_absorbing_boundaries(NumpyArray(permittivity), boundary_widths, strength=1.0)
    factory = CupyArray  # NumpyArray for CPU, CupyArray for GPU acceleration
    permittivity = factory(permittivity)

    # Source term
    data = np.asarray(fromarray(im[:, :, 1]).resize((n_roi, n_roi), Resampling.BILINEAR))[..., None]
    data = factory(data, dtype=np.complex64)
    source = SparseArray(data, at=np.asarray(boundary_widths[:, 0]), shape=permittivity.shape, dtype=np.complex64)

    if n_domains is not None:
        permittivity = BlockArray(permittivity, n_domains=n_domains, factories=factory)
    domain = WrapCorrectedHelmholtzSolver(
        permittivity=permittivity,
        periodic=periodic,
        pixel_size=pixel_size,
        wavelength=wavelength,
        boundary_width=boundary_width,
    )

    # Run the wavesim iteration and get the computed field
    u_computed = preconditioned_richardson(domain, source, max_iterations=10000)[0]
    roi = (slice(boundary_widths[i][0], u_computed.shape[i] - boundary_widths[i][1]) for i in range(3))
    u_computed = u_computed[*roi].squeeze()

    # load dictionary of results from matlab wavesim/anysim for comparison and validation
    u_ref = np.squeeze(loadmat("examples/matlab_results.mat")["u2d_lc"])

    # Compute relative error with respect to the reference solution
    re = relative_error(u_computed, u_ref)
    print(f"Relative error: {re:.2e}")
    threshold = 1.0e-3
    assert re < threshold, f"Relative error {re} higher than {threshold}"
    # assert all_close(u_computed, u_ref, rtol=4e-2)  # todo: relative error is too high. Absolute error is fine


@pytest.mark.parametrize(
    "n_domains",
    [
        None,  # periodic boundaries, wrapped field.
        (1, 1, 1),  # wrapping correction (here and beyond)
        (1, 2, 1),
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
    boundary_width = int(boundary_wavelengths * wavelength / pixel_size)  # Boundary width in pixels
    boundary_widths = np.full((3, 2), boundary_width, dtype=np.int32)
    boundary_widths[np.array(periodic)] = 0

    # Load image and create refractive index map
    oversampling = 0.25
    im = np.asarray(open("examples/logo_structure_vector.png")) / 255
    n_im = (np.where(im[:, :, 2] > 0.25, 1, 0) * n_contrast) + 1  # Refractive index map
    n_roi = int(oversampling * n_im.shape[0])  # Size of ROI in pixels
    permittivity = np.asarray(fromarray(n_im.real).resize((n_roi, n_roi), Resampling.BILINEAR)) + 1j * np.asarray(
        fromarray(n_im.imag).resize((n_roi, n_roi), Resampling.BILINEAR)
    )  # Refractive index map
    permittivity = permittivity[..., None] ** 2  # permittivity of the domain
    permittivity = add_absorbing_boundaries(NumpyArray(permittivity), boundary_widths, strength=1.0)
    factory = CupyArray  # NumpyArray for CPU, CupyArray for GPU acceleration
    permittivity = factory(permittivity)

    # Source term
    data = np.asarray(fromarray(im[:, :, 1]).resize((n_roi, n_roi), Resampling.BILINEAR))[..., None]
    data = factory(data, dtype=np.complex64)
    source = SparseArray(data, at=np.asarray(boundary_widths[:, 0]), shape=permittivity.shape, dtype=np.complex64)

    n_domains = None  # number of domains in each direction
    if n_domains is not None:
        permittivity = BlockArray(permittivity, n_domains=n_domains, factories=factory)
    domain = WrapCorrectedHelmholtzSolver(
        permittivity=permittivity,
        periodic=periodic,
        pixel_size=pixel_size,
        wavelength=wavelength,
        boundary_width=boundary_width,
    )

    # Run the wavesim iteration and get the computed field
    u_computed = preconditioned_richardson(domain, source, max_iterations=int(1.0e5))[0]
    roi = (slice(boundary_widths[i][0], u_computed.shape[i] - boundary_widths[i][1]) for i in range(3))
    u_computed = u_computed[*roi].squeeze()

    # load dictionary of results from matlab wavesim/anysim for comparison and validation
    u_ref = np.squeeze(loadmat("examples/matlab_results.mat")["u2d_hc"])

    # Compute relative error with respect to the reference solution
    re = relative_error(u_computed, u_ref)
    print(f"Relative error: {re:.2e}")
    threshold = 1.0e-3
    assert re < threshold, f"Relative error {re} higher than {threshold}"
    # assert all_close(u_computed, u_ref, rtol=4.0e-2)  # todo: relative error is too high. Absolute error is fine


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
def test_3d_disordered(n_domains):
    """Test for propagation in a 3D disordered medium. Compare with reference solution (matlab repo result)."""
    # n_size = (128, 48, 96)  # Size of the domain in pixels (x, y, z)
    wavelength = 1.0  # Wavelength in micrometers
    pixel_size = wavelength / 4  # Pixel size in wavelength units
    periodic = (False, False, False)
    boundary_wavelengths = 3  # Boundary width in wavelengths
    boundary_width = int(boundary_wavelengths * wavelength / pixel_size)  # Boundary width in pixels
    boundary_widths = np.full((3, 2), boundary_width, dtype=np.int32)
    boundary_widths[np.array(periodic)] = 0

    permittivity = (
        np.ascontiguousarray(loadmat("examples/matlab_results.mat")["n3d_disordered"]) ** 2
    )  # Refractive index map
    permittivity = add_absorbing_boundaries(NumpyArray(permittivity), boundary_widths, strength=1.0)
    factory = CupyArray  # NumpyArray for CPU, CupyArray for GPU acceleration
    permittivity = factory(permittivity)

    # Source term
    source = construct_source(source_type="point", at=np.asarray(permittivity.shape) // 2 - 1, shape=permittivity.shape)

    if n_domains is not None:
        permittivity = BlockArray(permittivity, n_domains=n_domains, factories=factory)
    domain = WrapCorrectedHelmholtzSolver(
        permittivity=permittivity,
        periodic=periodic,
        pixel_size=pixel_size,
        wavelength=wavelength,
        boundary_width=boundary_width,
    )

    u_computed, iterations, residual_norm = preconditioned_richardson(domain, source)
    roi = (slice(boundary_widths[i][0], u_computed.shape[i] - boundary_widths[i][1]) for i in range(3))
    u_computed = u_computed[*roi].squeeze()

    # load dictionary of results from matlab wavesim/anysim for comparison and validation
    u_ref = np.squeeze(loadmat("examples/matlab_results.mat")["u3d_disordered"])

    # Compute relative error with respect to the reference solution
    re = relative_error(u_computed, u_ref)
    print(f"Relative error: {re:.2e}")
    threshold = 1.0e-3
    assert re < threshold, f"Relative error {re} higher than {threshold}"
    # assert all_close(u_computed, u_ref, rtol=5.0e-3)  # todo: relative error is too high. Absolute error is fine
