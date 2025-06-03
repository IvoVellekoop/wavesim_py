"""
Helmholtz 1D example with glass plate
=====================================
Test for 1D propagation through glass plate.
Compare with reference solution (matlab repo result).
"""

import os
import numpy as np
from time import time
from scipy.io import loadmat
import sys

sys.path.append(".")
from wavesim.engine import BlockArray, CupyArray, NumpyArray, SparseArray
from wavesim.utilities import add_absorbing_boundaries
from wavesim.helmholtzdomain import HelmholtzSolver
from wavesim.iteration import preconditioned_richardson  # to run the wavesim iteration
from tests import all_close, relative_error
from __init__ import plot

if os.path.basename(os.getcwd()) == "examples":
    os.chdir("..")

# Parameters
wavelength = 1.0  # wavelength in micrometer (um)
periodic = (False, True, True)
pixel_size = wavelength / 4  # pixel size in wavelength units
n_size = (256, 1, 1)  # size of simulation domain (in pixels in x, y, and z direction)
boundary_width = 20  # width of the boundary in pixels
boundary_widths = np.full((3, 2), boundary_width, dtype=np.int32)
boundary_widths[np.array(periodic)] = 0

permittivity = np.ones(n_size, dtype=np.complex64)  # permittivity of the domain
permittivity[99:130] = 1.5  # glass plate
permittivity = add_absorbing_boundaries(NumpyArray(permittivity**2), boundary_widths, strength=1.0)
factory = CupyArray  # NumpyArray for CPU, CupyArray for GPU acceleration
permittivity = factory(permittivity)

# construct source
source_pos = np.asarray(boundary_widths[:, 0])  # point source at the left boundary
source = SparseArray.point(at=source_pos, shape=permittivity.shape)

n_domains = None  # (1, 1, 1)
if n_domains is not None:
    permittivity = BlockArray(permittivity, n_domains=n_domains, factories=factory)
domain = HelmholtzSolver(
    permittivity=permittivity,
    pixel_size=pixel_size,
    periodic=periodic,
    wavelength=wavelength,
    boundary_width=boundary_width,
)

# Run the wavesim iteration and get the computed field
start = time()
u_computed, iterations, residual_norm = preconditioned_richardson(domain, source, max_iterations=2000)
end = time() - start
print(
    f"\nTime {end:2.2f} s; Iterations {iterations}; Residual norm {residual_norm:.3e}; Time per iteration {end/iterations:.4f} s"
)
roi = slice(boundary_width, -boundary_width)
u_computed = u_computed.squeeze()[roi]

# load dictionary of results from matlab wavesim/anysim for comparison and validation
u_ref = np.squeeze(loadmat("examples/matlab_results.mat")["u"])

# Compute relative error with respect to the reference solution
re = relative_error(u_computed, u_ref)
print(f"Relative error: {re:.2e}")

# Plot the results
plot(u_computed, u_ref, re)

threshold = 1.0e-3
assert re < threshold, f"Relative error higher than {threshold}"
assert all_close(u_computed, u_ref, rtol=4e-2)
