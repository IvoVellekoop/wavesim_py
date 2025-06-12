""" 
Maxwell's equations for 2D propagation.
=======================================
Test for Maxwell's equations for 2D propagation. 
Compare with reference solution (matlab repo result).
"""

import os
import sys

import numpy as np
from time import time
from scipy.io import loadmat
from scipy.signal.windows import gaussian

sys.path.append(".")
from wavesim.engine import CupyArray, NumpyArray, SparseArray
from wavesim.engine.index_utils import roi_start
from wavesim.maxwelldomain import Maxwell
from wavesim.iteration import preconditioned_richardson
from wavesim.utilities import add_absorbing_boundaries
from tests import relative_error
from __init__ import plot_computed_and_reference

if os.path.basename(os.getcwd()) == "examples":
    os.chdir("..")

# Parameters
wavelength = 1.0  # Wavelength in micrometers (um)
pixel_size = wavelength / 8  # Pixel size in wavelength units
periodic = (False, False, True)
boundary_wavelengths = 5  # Boundary width in wavelengths
boundary_width = int(boundary_wavelengths * wavelength / pixel_size)  # Boundary width in pixels

# Size of the simulation domain
sim_size = np.array([16, 32])  # Simulation size in micrometers
n_size = sim_size * wavelength / pixel_size  # Size of the simulation domain in pixels
n_size = tuple(n_size.astype(int)) + (1,)  # Add 3rd dimension for z-axis

# Generate a refractive index map
epsilon1 = 1.0
epsilon2 = 2.0 ** 2
permittivity = np.full(n_size, epsilon1, dtype=np.complex64)  # medium 1
permittivity[n_size[0] // 2 :, ...] = epsilon2  # medium 2

factory = CupyArray  # NumpyArray for CPU, CupyArray for GPU acceleration
permittivity, roi = add_absorbing_boundaries(factory(permittivity), boundary_width, strength=1.0, periodic=periodic)

# Source term
# define plane wave source with Gaussian intensity profile with incident angle theta
m = n_size[1] // 2  # number of points in the Gaussian window
alpha = 3  # Width factor in MATLAB gausswin
# gausswin(m, alpha) from MATLAB gives the same output as gaussian(m, std) from scipy.signal.windows
std = (m - 1) / (2 * alpha)  # Standard deviation, sigma

theta = np.pi / 4  # angle of plane wave
kx = 2 * np.pi / wavelength * np.sin(theta)
x = np.arange(1, n_size[1] + 1) * pixel_size

source_amplitude = factory(
    np.concatenate((gaussian(m, std) * np.exp(1j * kx * x[:m]), np.zeros(m))).reshape(1, 1, -1, 1),
    dtype=np.complex64,
)

source = SparseArray(
    source_amplitude, 
    at=(2, *roi_start(roi)),  # 2 for z-polarization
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
u, iterations, residual_norm = preconditioned_richardson(domain, source)
sim_time = time() - start
print(f"Time {sim_time:2.2f} s; Iterations {iterations}; Time per iteration {sim_time / iterations:.4f} s")
print(f"(Residual norm {residual_norm:.2e})")
u = u[:, *roi].squeeze()

# load dictionary of results from matlab wavesim/anysim for comparison and validation
u_ref = np.squeeze(loadmat("examples/matlab_results.mat")["maxwell_2d"])
u_ref = np.moveaxis(u_ref, -1, 0)  # polarization is in the last axis in MATLAB
u_ref = u_ref[(1, 0, 2), ...]  # x and y polarization are switched in MATLAB

# Compute relative error with respect to the reference solution
re = relative_error(u, u_ref)
print(f"Relative error with reference: {re:.2e}")

# Plot the results
plot_computed_and_reference(u[2, ...], u_ref[2, ...], re)  # Plot the z-polarization component

threshold = 1.0e-3
assert re < threshold, f"Relative error {re} higher than {threshold}"
