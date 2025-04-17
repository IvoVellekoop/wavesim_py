"""
Helmholtz 1D analytical test
============================
Test to compare the result of Wavesim to analytical results. 
Compare 1D free-space propagation with analytic solution.
"""

import sys
import numpy as np
from time import time

sys.path.append(".")
from simulate import simulate
from tests import analytical_solution, all_close, relative_error
from __init__ import plot_computed_and_reference

# Parameters
wavelength = 1.0  # wavelength in micrometer (um)
periodic = (False, True, True)
pixel_size = wavelength / 4  # pixel size in wavelength units
boundary_wavelengths = 5  # boundary width in wavelengths

# Refractive index map
n_size = (512, 1, 1)  # size of simulation domain (in pixels in x, y, and z direction). We want to set up a 1D simulation, so y and z are 1.
permittivity = np.ones(n_size, dtype=np.complex64)  # permittivity (refractive index squared) of 1

source_position = np.asarray(n_size) // 2  # source position (in pixels), center of the domain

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

# Compute the analytical solution
c = pixel_size * np.arange(n_size[0])
c = c - c[source_position[0]]
u_ref = analytical_solution(c, wavelength)

# Compute relative error with respect to the analytical solution
re = relative_error(u, u_ref)
print(f"Relative error: {re:.2e}")

# Plot the results
plot_computed_and_reference(u, u_ref, re)

threshold = 1.0e-3
assert re < threshold, f"Relative error higher than {threshold}"
assert all_close(u, u_ref, rtol=4e-2)
