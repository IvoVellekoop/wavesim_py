""" 
Helmholtz 2D homogeneous medium example
=======================================
Example for propagation in 2D homogeneous medium.
"""

import sys
import numpy as np
from time import time

sys.path.append(".")
from simulate import simulate
from __init__ import plot_computed

# Parameters
wavelength = 1.0  # Wavelength in micrometers
pixel_size = wavelength / 4  # Pixel size in wavelength units
periodic = (False, False, True)
boundary_wavelengths = 5  # Boundary width in wavelengths

# Size of the simulation domain
sim_size = np.array([50, 50])  # Simulation size in micrometers
n_size = sim_size * wavelength / pixel_size  # Size of the simulation domain in pixels
n_size = tuple(n_size.astype(int)) + (1,)  # Convert to integer for indexing

# Create permittivity map with a homogeneous medium
permittivity = np.ones(n_size, dtype=np.complex64)  # Permittivity (refractive index squared) of 1

# Source term
source_position = np.asarray(permittivity.shape) // 2 - [1, 1, 0]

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

plot_computed(u, n_size, pixel_size)
