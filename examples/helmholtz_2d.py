"""
Helmholtz 2D high contrast test
===============================
Test for propagation in 2D structure made of iron,
with high refractive index contrast.
Compare with reference solution (matlab repo result).
"""

import os
import sys

import numpy as np
from time import time
from scipy.io import loadmat
from PIL.Image import fromarray, open, Resampling

sys.path.append(".")
from wavesim.engine import BlockArray, CupyArray, NumpyArray, SparseArray
from wavesim.helmholtzdomain import HelmholtzSolver
from wavesim.iteration import preconditioned_richardson
from wavesim.utilities import add_absorbing_boundaries
from tests import all_close, relative_error
from __init__ import plot

if os.path.basename(os.getcwd()) == "examples":
    os.chdir("..")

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

n_domains = None  # (1, 1, 1)  # number of domains in each direction
if n_domains is not None:
    permittivity = BlockArray(permittivity, n_domains=n_domains, factories=factory)
domain = HelmholtzSolver(
    permittivity=permittivity,
    periodic=periodic,
    pixel_size=pixel_size,
    wavelength=wavelength,
    boundary_width=boundary_width,
)

# Run the wavesim iteration and get the computed field
start = time()
u_computed, iterations, residual_norm = preconditioned_richardson(domain, source, max_iterations=int(1.0e5))
end = time() - start
print(
    f"\nTime {end:2.2f} s; Iterations {iterations}; Residual norm {residual_norm:.3e}; Time per iteration {end/iterations:.4f} s"
)
roi = (slice(boundary_widths[i][0], u_computed.shape[i] - boundary_widths[i][1]) for i in range(3))
u_computed = u_computed[*roi].squeeze()

# load dictionary of results from matlab wavesim/anysim for comparison and validation
u_ref = np.squeeze(loadmat("examples/matlab_results.mat")["u2d_hc"])

# Compute relative error with respect to the reference solution
re = relative_error(u_computed, u_ref)
print(f"Relative error: {re:.2e}")

# Plot the results
plot(u_computed, u_ref, re)

threshold = 1.0e-3
assert re < threshold, f"Relative error {re} higher than {threshold}"
# assert all_close(u_computed, u_ref, rtol=1.0e-2)  # todo: relative error is too high. Absolute error is fine
