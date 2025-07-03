""" 
Maxwell's equations for 2D propagation.
=======================================
Test for Maxwell's equations for 2D propagation. 
Compare with reference solution (matlab repo result).
"""

import numpy as np
from time import time
from scipy.io import loadmat

import sys
sys.path.append(".")
from wavesim.utilities.create_source import gaussian_beam
from wavesim.simulate import simulate
from tests import relative_error
from __init__ import plot_computed_and_reference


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
    if iteration % 100 == 0:
        print(f"Iteration {iteration}: Residual Norm = {residual_norm:.2e}")

    # Stop the loop if iteration exceeds 1000
    if iteration > 1000:
        return False

    return True


# Parameters
wavelength = 1.0  # Wavelength in micrometer (μm)
pixel_size = wavelength / 8  # Pixel size in wavelength units
periodic = (False, False, True)
boundary_wavelengths = 5  # Boundary width in wavelengths

# Size of the simulation domain
sim_size = np.array([16, 32])  # Simulation size in micrometer in micrometer (μm)
n_size = sim_size * wavelength / pixel_size  # Size of the simulation domain in pixels
n_size = tuple(n_size.astype(int)) + (1,)  # Add 3rd dimension for z-axis

# Generate a refractive index map
epsilon1 = 1.0
epsilon2 = 2.0 ** 2
permittivity = np.full(n_size, epsilon1, dtype=np.complex64)  # medium 1
permittivity[n_size[0] // 2 :, ...] = epsilon2  # medium 2

# Create a plane wave source with Gaussian intensity profile with incident angle theta
source_values, source_position = gaussian_beam(
    shape=(sim_size[1]//2),  # source shape, 1D in Y direction, in micrometer (μm)
    position=[2, 0, 0, 0],  # source position in [polarization axis, x , y, z]. 2 for z-polarization. x, y, z in micrometer (μm)
    source_plane='y',
    wavelength=wavelength, 
    pixel_size=pixel_size,
    theta=np.pi / 4, 
    alpha=3, 
)

# Run the wavesim iteration and get the computed field
start = time()
u, iterations, residual_norm = simulate(
    permittivity=permittivity, 
    sources=[ (source_values, source_position) ], 
    wavelength=wavelength, 
    pixel_size=pixel_size, 
    boundary_wavelengths=boundary_wavelengths, 
    periodic=periodic,
    callback=simulation_callback
)
sim_time = time() - start
print(f"Time {sim_time:2.2f} s; Iterations {iterations}; Time per iteration {sim_time / iterations:.4f} s")
print(f"(Residual norm {residual_norm:.2e})")

# load dictionary of results from matlab wavesim/anysim for comparison and validation
u_ref = np.squeeze(loadmat("examples/matlab_results.mat")["maxwell_2d"])
u_ref = np.moveaxis(u_ref, -1, 0)  # polarization is in the last axis in MATLAB
u_ref = u_ref[(1, 0, 2), ...]  # x and y polarization are switched in MATLAB

# Compute relative error with respect to the reference solution
re = relative_error(u, u_ref)
print(f"Relative error with reference: {re:.2e}")

# Plot the results
plot_computed_and_reference(u[2, ...], u_ref[2, ...], pixel_size, re)  # Plot the z-polarization component

threshold = 1.0e-3
assert re < threshold, f"Relative error {re} higher than {threshold}"
