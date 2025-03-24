""" 
Helmholtz 2D homogeneous medium example
=======================================
Example for propagation in 2D homogeneous medium.
"""

import sys
import numpy as np
from time import time
import matplotlib.pyplot as plt
from matplotlib import colors

sys.path.append(".")
from wavesim.engine import BlockArray, CupyArray, NumpyArray, SparseArray
from __init__ import construct_source
from wavesim.helmholtzdomain import HelmholtzDomain
from wavesim.iteration import preconditioned_richardson
from wavesim.utilities import add_absorbing_boundaries, normalize

sim_size = np.array([50, 50])  # Simulation size in micrometers
periodic = (False, False, True)
wavelength = 1.0  # Wavelength in micrometers
pixel_size = wavelength / 4  # Pixel size in wavelength units
boundary_wavelengths = 10  # Boundary width in wavelengths
boundary_width = int(boundary_wavelengths * wavelength / pixel_size)  # Boundary width in pixels
boundary_widths = np.full((3, 2), boundary_width, dtype=np.int32)
boundary_widths[np.array(periodic)] = 0

# Size of the simulation domain
n_size = sim_size * wavelength / pixel_size  # Size of the simulation domain in pixels
n_size = tuple(n_size.astype(int)) + (1,)  # Convert to integer for indexing

permittivity = np.ones(n_size, dtype=np.complex64)  # Refractive index map
permittivity = add_absorbing_boundaries(NumpyArray(permittivity), boundary_widths, strength=1.0)
factory = CupyArray  # NumpyArray for CPU, CupyArray for GPU acceleration
permittivity = factory(permittivity)

# Source term
source = construct_source(source_type='point', at=np.asarray(permittivity.shape) // 2 - [1, 1, 0], shape=permittivity.shape)

n_domains = None  # number of domains in each direction
if n_domains is not None:
    permittivity = BlockArray(permittivity, n_domains=n_domains, factories=factory)
domain = HelmholtzDomain(permittivity=permittivity, periodic=periodic, wavelength=wavelength, pixel_size=pixel_size)

# Run the wavesim iteration and get the computed field
start = time()
u_computed, iterations, residual_norm = preconditioned_richardson(domain, source, max_iterations=int(1.0e4))
end = time() - start
print(f"\nTime {end:2.2f} s; Iterations {iterations}; Residual norm {residual_norm:.3e}; Time per iteration {end/iterations:.4f} s")
roi = (slice(boundary_widths[i][0], u_computed.shape[i]-boundary_widths[i][1]) for i in range(3))
u_computed = u_computed[*roi].squeeze()

# %% plot the field
extent = np.array([0, n_size[0], n_size[1], 0]) * pixel_size
u = normalize(np.abs(u_computed.T))
plt.imshow(u, cmap="inferno", extent=extent, norm=colors.LogNorm())
plt.xlabel(r"$x~(\mu m)$")
plt.ylabel(r"$y~(\mu m)$")
cbar = plt.colorbar(fraction=0.046, pad=0.04)
cbar.ax.set_title(r"$|E|$")
plt.tight_layout()
plt.show()
plt.close('all')
