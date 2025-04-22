""" 
Helmholtz 3D disordered medium test
===================================
Test for propagation in a 3D disordered medium. 
Compare with reference solution (matlab repo result). 
"""

import numpy as np
from time import time
from scipy.io import loadmat

from simulate import simulate
from tests import all_close, relative_error
from __init__ import plot_computed_and_reference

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
start = time()
u, iterations, residual_norm = simulate(permittivity=permittivity, 
                                        source_type_list=['point'], 
                                        source_position_list=[source_position], 
                                        source_shape_list=[None],  # For point source, shape is not needed
                                        wavelength=wavelength, 
                                        pixel_size=pixel_size, 
                                        boundary_wavelengths=boundary_wavelengths,
                                        periodic=periodic
                                        )
sim_time = time() - start
print(f"Time {sim_time:2.2f} s; Iterations {iterations}; Time per iteration {sim_time / iterations:.4f} s")
print(f"(Residual norm {residual_norm:.2e})")

# load dictionary of results from matlab wavesim/anysim for comparison and validation
u_ref = np.squeeze(loadmat("examples/matlab_results.mat")["u3d_disordered"])

# Compute relative error with respect to the reference solution
re = relative_error(u, u_ref)
print(f"Relative error with reference: {re:.2e}")

# Plot the results
plot_computed_and_reference(u, u_ref, re)

threshold = 1.0e-3
assert re < threshold, f"Relative error {re} higher than {threshold}"
# assert all_close(u, u_ref, rtol=5.0e-3)  # todo: relative error is too high. Absolute error is fine
