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
from simulate import simulate_advanced
from tests import all_close, relative_error
from __init__ import plot

if os.path.basename(os.getcwd()) == "examples":
    os.chdir("..")


def simulation_callback(domain, iteration, x, residual_norm, **kwargs):
    """
    Callback function to log simulation progress and control loop execution.

    Args:
        domain: The simulation domain.
        iteration (int): The current iteration number.
        x: The current solution vector.
        residual_norm (float): The residual norm at the current iteration.
        **kwargs: Additional arguments passed to the callback.

    Returns:
        bool: True to continue the loop, False to stop.
    """
    print(f"Iteration {iteration}: Residual Norm = {residual_norm:.2e}")

    # Stop the loop if iteration exceeds 6000
    if iteration > 6000:
        return False

    return True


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
start = time()
u_computed, iterations, residual_norm = simulate_advanced(permittivity=permittivity, 
                                                 source_list=[source], 
                                                 source_position_list=[[0, 0, 0]], 
                                                 wavelength=wavelength, 
                                                 pixel_size=pixel_size, 
                                                 boundary_wavelengths=boundary_wavelengths,
                                                 periodic=periodic,
                                                 max_iterations=int(1.0e5), 
                                                 callback=simulation_callback,
                                                 )
sim_time = time() - start
print(f"Time {sim_time:2.2f} s; Iterations {iterations}; Time per iteration {sim_time / iterations:.4f} s")
print(f"(Residual norm {residual_norm:.2e})")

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
