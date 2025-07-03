"""
Run Helmholtz example
=====================
Example script to run a simulation of a point source in a 
random refractive index map using the Helmholtz equation.
"""

import numpy as np
from time import time

import sys
sys.path.append(".")
from wavesim.utilities.create_medium import random_permittivity
from wavesim.utilities.create_source import point_source
from wavesim.simulate import simulate
from __init__ import plot_computed

# Parameters
wavelength = 1.0  # Wavelength in micrometer (μm)
pixel_size = wavelength / 4  # Pixel size in wavelength units
periodic = (False, False, False)
boundary_wavelengths = 5  # Boundary width in wavelengths

# Size of the simulation domain
sim_size = 50 * np.array([1, 1, 1])  # Simulation size in micrometer (μm)
n_size = sim_size / pixel_size  # Size of the simulation domain in pixels
n_size = tuple(n_size.astype(int))  # Convert to integer for indexing

# Create permittivity map with a random medium
permittivity = random_permittivity(n_size)

# Source term
source_values, source_position = point_source(
    position=sim_size//2,  # source position in the center of the domain in micrometer (μm)
    wavelength=wavelength,
    pixel_size=pixel_size
)

# Run the wavesim iteration and get the computed field
start = time()
u, iterations, residual_norm = simulate(
    permittivity=permittivity, 
    sources=[ (source_values, source_position) ], 
    wavelength=wavelength, 
    pixel_size=pixel_size, 
    periodic=periodic, 
    boundary_wavelengths=boundary_wavelengths, 
    n_domains=None
)
sim_time = time() - start
print(f"Time {sim_time:2.2f} s; Iterations {iterations}; Time per iteration {sim_time / iterations:.4f} s")
print(f"(Residual norm {residual_norm:.2e})")

plot_computed(u, pixel_size)
