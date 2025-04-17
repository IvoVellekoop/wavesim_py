"""
Run Helmholtz example
=====================
Example script to run a simulation of a point source in a 
random refractive index map using the Helmholtz equation.
"""

import sys
import numpy as np
from time import time

sys.path.append(".")
from simulate import simulate
from __init__ import random_permittivity, plot_computed

# Parameters
wavelength = 1.0  # Wavelength in micrometers
pixel_size = wavelength / 4  # Pixel size in wavelength units
periodic = (False, False, False)
boundary_wavelengths = 5  # Boundary width in wavelengths

# Size of the simulation domain
sim_size = 50 * np.array([1, 1, 1])  # Simulation size in micrometers
n_size = sim_size * wavelength / pixel_size  # Size of the simulation domain in pixels
n_size = tuple(n_size.astype(int))  # Convert to integer for indexing

# Create permittivity map with a random medium
permittivity = random_permittivity(n_size)

# Source term
source_position = np.asarray(permittivity.shape) // 2  # Source position (in pixels), center of the domain

# Run the wavesim iteration and get the computed field
start = time()
u, iterations, residual_norm = simulate(permittivity=permittivity,
                                        source_type_list=['point'],
                                        source_position_list=[source_position],
                                        source_shape_list=[None],  # For point source, shape is not needed
                                        wavelength=wavelength,
                                        pixel_size=pixel_size,
                                        periodic=periodic,
                                        boundary_wavelengths=boundary_wavelengths,
                                        n_domains=None
                                        )
sim_time = time() - start
print(f"Time {sim_time:2.2f} s; Iterations {iterations}; Time per iteration {sim_time / iterations:.4f} s")
print(f"(Residual norm {residual_norm:.2e})")

plot_computed(u, n_size, pixel_size)
