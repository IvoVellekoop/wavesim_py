"""
Helmholtz 2D example with a medium interface.
This example simulates the propagation of a wave through a 2D medium with an interface of two media with different refractive indices.
"""

import numpy as np
from time import time

import sys
sys.path.append(".")
from wavesim.utilities import construct_source
from wavesim.simulate import simulate_advanced
from __init__ import plot_computed

# Parameters
wavelength = 1.0  # wavelength in micrometer (um)
pixel_size = wavelength / 8  # Pixel size in wavelength units
periodic = (False, False, False)
boundary_wavelengths = 10  # Boundary width in wavelengths

# Create refractive index map
n_size = (256, 128, 64)  # Size of the simulation domain in pixels
refractive_index = np.ones(n_size, dtype=np.complex64)  # background refractive index of 1
refractive_index[:, n_size[1] // 2:, :] = 2.0  # medium with refractive index of 2 in the lower half of the domain

# Create a plane wave source with Gaussian intensity profile with incident angle theta

# Create a Gaussian beam source in 1D in the x direction
source = construct_source(source_type='gaussian_beam', shape=(n_size[0]//2, 1, 1))

# Give it a phase shift corresponding to the incident angle
theta = np.pi / 4  # incident angle in radians
kx = 2 * np.pi / wavelength * np.sin(theta)
x = np.arange(1, n_size[0]//2 + 1) * pixel_size
source = source * np.exp(1j * kx * x)[:, None, None]

# Multiply the source by a Gaussian beam profile in the z direction (for the 3D case)
source_z = construct_source(source_type='gaussian_beam', shape=(1, 1, n_size[2]))
source = source * source_z

# Run the wavesim iteration and get the computed field
start = time()
u, iterations, residual_norm = simulate_advanced(permittivity=refractive_index**2,
                                                 sources=[(source, [0, 0, 0])],
                                                 wavelength=wavelength,
                                                 pixel_size=pixel_size,
                                                 boundary_wavelengths=boundary_wavelengths,
                                                 periodic=periodic
                                                 )
sim_time = time() - start
print(f"Time {sim_time:2.2f} s; Iterations {iterations}; Time per iteration {sim_time / iterations:.4f} s")
print(f"(Residual norm {residual_norm:.2e})")

plot_computed(u, n_size, pixel_size, normalize_x=False)
