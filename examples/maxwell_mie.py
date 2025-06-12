"""
Maxwell's equations for Mie scattering.
=======================================
Test for Maxwell's equations for Mie scattering. 
Compare with reference solution (matlab repo result).
"""

import os
import sys

import numpy as np
from time import time
from scipy.io import loadmat
from scipy.signal.windows import tukey

sys.path.append(".")
from wavesim.engine import CupyArray, NumpyArray, SparseArray
from wavesim.engine.index_utils import roi_start
from wavesim.utilities import add_absorbing_boundaries, create_sphere
from wavesim.maxwelldomain import Maxwell
from wavesim.iteration import preconditioned_richardson
from tests import relative_error
from __init__ import plot_computed_and_reference

if os.path.basename(os.getcwd()) == "examples":
    os.chdir("..")

# Parameters
wavelength = 1.0  # Wavelength in micrometers (um)
pixel_size = wavelength / 5  # Pixel size in wavelength units
periodic = (False, False, False)
boundary_wavelengths = 4  # Boundary width in wavelengths
boundary_width = int(boundary_wavelengths * wavelength / pixel_size)  # width of the boundary in pixels
n_size = (120, 120, 120)  # Size of the simulation domain in pixels
factory = CupyArray  # NumpyArray for CPU, CupyArray for GPU acceleration

# Generate a refractive index map
sphere_radius = 6.0
sphere_epsilon = 1.2**2  # Permittivity of the sphere
bg_epsilon = 1**2  # Permittivity of the background
permittivity, x_r, y_r, z_r = create_sphere(n_size, pixel_size, sphere_radius, sphere_epsilon, bg_epsilon)
permittivity = factory(permittivity, dtype=np.complex64)
permittivity, roi = add_absorbing_boundaries(permittivity, boundary_width, strength=1.0, periodic=periodic)

# Source term
# calculate source prefactor
k = np.sqrt(bg_epsilon) * 2 * np.pi / wavelength
prefactor = 2 * k / (1.0j * pixel_size)

# Linearly-polarized apodized plane wave
# (filter edges to reduce diffraction and the source extends into the absorbing boundaries)
src0 = tukey(n_size[0], 0.5).reshape((1, -1, 1, 1))
src1 = tukey(n_size[1], 0.5).reshape((1, 1, -1, 1))
source_amplitude = factory(prefactor * np.exp(1.0j * k * z_r[0, 0, 0]) * src0 * src1, dtype=np.complex64)
source = SparseArray(
    source_amplitude, 
    at=(1, *roi_start(roi)),  # 1 for y-polarization
    shape=(3, *permittivity.shape), 
    dtype=np.complex64
)

domain = Maxwell(
    permittivity=permittivity,
    pixel_size=pixel_size,
    wavelength=wavelength,
)

# Run the wavesim iteration and get the computed field
start = time()
u_sphere, iterations, residual_norm = preconditioned_richardson(domain, source)
sim_time = time() - start
print(f"Time {sim_time:2.2f} s; Iterations {iterations}; Time per iteration {sim_time / iterations:.4f} s")
print(f"(Residual norm {residual_norm:.2e})")
u_sphere = u_sphere[:, *roi]

# Run similar simulation, but without the medium (to get the background field)
permittivity_bg = factory(bg_epsilon, shape=n_size, dtype=np.complex64)
permittivity_bg, _ = add_absorbing_boundaries(permittivity_bg, boundary_width, strength=1.0, periodic=periodic)

domain2 = Maxwell(
    permittivity=permittivity_bg,
    pixel_size=pixel_size,
    wavelength=wavelength,
)
start = time()
u_bg, iterations, residual_norm = preconditioned_richardson(domain2, source)
sim_time = time() - start
print(f"Time {sim_time:2.2f} s; Iterations {iterations}; Time per iteration {sim_time / iterations:.4f} s")
print(f"(Residual norm {residual_norm:.2e})")
u_bg = u_bg[:, *roi]

# Subtract background to get the scattered field
u = (u_sphere - u_bg)[1, n_size[0]//2, ...]  # 2D section of the y-polarization component to compare with analytical solution

# load results from matlab wavesim for comparison and validation
u_ref = np.squeeze(loadmat("examples/matlab_results.mat")["maxwell_mie"])

# Compute relative error with respect to the reference solution
re = relative_error(u, u_ref)
print(f"Relative error: {re:.2e}")

# Plot the results
plot_computed_and_reference(u, u_ref, re)

threshold = 2.0e-2  # In this simulation, the maximum accuracy is limited by the discretization of the Mie sphere, and can be further improved by performing the simulation on a finer grid. (Osnabrugge et al., 2021)
assert re < threshold, f"Relative error {re} higher than {threshold}"