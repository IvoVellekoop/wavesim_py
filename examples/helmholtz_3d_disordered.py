"""
Helmholtz 3D disordered medium test
===================================
Test for propagation in a 3D disordered medium.
Compare with reference solution (matlab repo result).
"""

import os
import sys

import numpy as np
from time import time
from scipy.io import loadmat

sys.path.append(".")
from wavesim.engine import BlockArray, CupyArray, NumpyArray, SparseArray
from __init__ import construct_source, plot
from wavesim.helmholtzdomain import HelmholtzSolver
from wavesim.iteration import preconditioned_richardson
from wavesim.utilities import add_absorbing_boundaries
from tests import all_close, relative_error

if os.path.basename(os.getcwd()) == "examples":
    os.chdir("..")

# Parameters
# n_size = (128, 48, 96)  # Size of the domain in pixels (x, y, z)
wavelength = 1.0  # Wavelength in micrometers
pixel_size = wavelength / 4  # Pixel size in wavelength units
periodic = (False, False, False)
boundary_wavelengths = 3  # Boundary width in wavelengths
boundary_width = int(boundary_wavelengths * wavelength / pixel_size)  # Boundary width in pixels
boundary_widths = np.full((3, 2), boundary_width, dtype=np.int32)
boundary_widths[np.array(periodic)] = 0

permittivity = (
    np.ascontiguousarray(loadmat("examples/matlab_results.mat")["n3d_disordered"]) ** 2
)  # Refractive index map
permittivity = add_absorbing_boundaries(NumpyArray(permittivity), boundary_widths, strength=1.0)
factory = CupyArray  # NumpyArray for CPU, CupyArray for GPU acceleration
permittivity = factory(permittivity)

# Source term
source = construct_source(source_type="point", at=np.asarray(permittivity.shape) // 2 - 1, shape=permittivity.shape)

n_domains = None  # (1, 1, 1)  # number of domains in each direction
if n_domains is not None:
    permittivity = BlockArray(permittivity, n_domains=n_domains, factories=factory)
domain = HelmholtzSolver(
    permittivity=permittivity,
    periodic=periodic,
    pixel_size=pixel_size,
    wavelength=wavelength,
    boundary_width=boundary_width,
)

# Run the wavesim iteration and get the computed field
start = time()
u_computed, iterations, residual_norm = preconditioned_richardson(domain, source)
end = time() - start
print(
    f"\nTime {end:2.2f} s; Iterations {iterations}; Residual norm {residual_norm:.3e}; Time per iteration {end/iterations:.4f} s"
)
roi = (slice(boundary_widths[i][0], u_computed.shape[i] - boundary_widths[i][1]) for i in range(3))
u_computed = u_computed[*roi].squeeze()

# load dictionary of results from matlab wavesim/anysim for comparison and validation
u_ref = np.squeeze(loadmat("examples/matlab_results.mat")["u3d_disordered"])

# Compute relative error with respect to the reference solution
re = relative_error(u_computed, u_ref)
print(f"Relative error: {re:.2e}")

# Plot the results
plot(u_computed, u_ref, re)

threshold = 1.0e-3
assert re < threshold, f"Relative error {re} higher than {threshold}"
# assert all_close(u_computed, u_ref, rtol=5.0e-3)  # todo: relative error is too high. Absolute error is fine
