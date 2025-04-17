"""
Helmholtz 3D lens test
=======================
3D simulation for propagation through a lens, 
with a point source at one edge of the domain.
"""

import sys
import numpy as np
from time import time
from scipy.io import loadmat

sys.path.append(".")
from simulate import simulate
from __init__ import plot_computed

# Parameters
wavelength = 1.  # Wavelength in micrometers
pixel_size = wavelength / 4  # Pixel size in micrometers

# Load refractive index map from a .mat file and square it to get permittivity.
# Contains a lens with a radius of 2 um and refractive index of 1.5. The background refractive index is 1.0.
permittivity = np.ascontiguousarray(loadmat('examples/test_lens.mat')['w']).astype(np.complex64) ** 2

n_size = permittivity.shape  # Size of the simulation domain in pixels
source_shape = (1, n_size[1], n_size[2])  # Shape of the source (2D in YZ plane)

# Run the wavesim iteration and get the computed field
start = time()
u, iterations, residual_norm = simulate(permittivity=permittivity, 
                                        source_type_list=['gaussian_beam'],
                                        source_position_list=[[0, 0, 0]],
                                        source_shape_list=[source_shape],
                                        wavelength=wavelength,
                                        pixel_size=pixel_size
                                        )
sim_time = time() - start
print(f"Time {sim_time:2.2f} s; Iterations {iterations}; Time per iteration {sim_time / iterations:.4f} s")
print(f"(Residual norm {residual_norm:.2e})")

plot_computed(u, n_size, pixel_size)
