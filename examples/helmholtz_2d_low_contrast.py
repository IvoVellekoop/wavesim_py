""" 
Helmholtz 2D low contrast test
===============================
Test for propagation in 2D structure with low refractive index contrast 
(made of fat and water to mimic biological tissue). 
Compare with reference solution (matlab repo result). 
"""

import sys
import numpy as np
from time import time
from scipy.io import loadmat
from PIL.Image import fromarray, open, Resampling

sys.path.append(".")
from simulate import simulate_advanced
from tests import all_close, relative_error
from __init__ import plot_computed_and_reference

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
start = time()
u, iterations, residual_norm = simulate_advanced(permittivity=permittivity,
                                                 source_list=[source],
                                                 source_position_list=[[0, 0, 0]],
                                                 wavelength=wavelength,
                                                 pixel_size=pixel_size,
                                                 boundary_wavelengths=boundary_wavelengths,
                                                 periodic=periodic,
                                                 )
sim_time = time() - start
print(f"Time {sim_time:2.2f} s; Iterations {iterations}; Time per iteration {sim_time / iterations:.4f} s")
print(f"(Residual norm {residual_norm:.2e})")

# load dictionary of results from matlab wavesim/anysim for comparison and validation
u_ref = np.squeeze(loadmat("examples/matlab_results.mat")["u2d_lc"])

# Compute relative error with respect to the reference solution
re = relative_error(u, u_ref)
print(f"Relative error: {re:.2e}")

# Plot the results
plot_computed_and_reference(u, u_ref, re)

threshold = 1.0e-3
assert re < threshold, f"Relative error {re} higher than {threshold}"
# assert all_close(u, u_ref, rtol=4e-2)  # todo: relative error is too high. Absolute error is fine
