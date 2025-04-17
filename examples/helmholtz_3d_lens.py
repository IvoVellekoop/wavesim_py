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
import matplotlib.pyplot as plt
from matplotlib import colors

sys.path.append(".")
from simulate import simulate
from wavesim.utilities import normalize

def simulation_callback(domain, iteration, x, residual_norm, **kwargs):
    """
    Callback function to log simulation progress and control loop execution.

    Args:
        domain: The simulation domain.
        iteration (int): The current iteration number.
        x: The current solution vector.
        residual_norm (float): The residual norm at the current iteration.
        **kwargs: Additional arguments passed to the callback.

    Returns:
        bool: True to continue the loop, False to stop.
    """
    print(f"Iteration {iteration}: Residual Norm = {residual_norm:.2e}")

    # Stop the loop if iteration exceeds 100
    if iteration > 100:
        return False

    return True

# Load refractive index map. Contains a lens with a refractive index of 1.5, and background refractive index of 1.0.
cube_side = 60  # Cube side length in micrometers (60 or 100 um)
if cube_side == 60:  # 60 um cube (lens with a radius of 2 um)
    file_name = 'examples/test_lens_ra2_rb10_rc10.mat'
elif cube_side == 100:  # 100 um cube (lens with a radius of 5 um)
    file_name = 'examples/test_lens_ra5_rb15_rc15.mat'
permittivity = np.ascontiguousarray(loadmat(file_name)['w']).astype(np.complex64) ** 2

n_size = permittivity.shape  # Size of the simulation domain in pixels
source_shape = (1, n_size[1], n_size[2])  # Shape of the source (2D in YZ plane)

start = time()
u, iterations, residual_norm = simulate(permittivity=permittivity, 
                                        source_type_list=['gaussian_beam'],
                                        source_position_list=[[0, 0, 0]],
                                        source_shape_list=[source_shape],
                                        #callback=simulation_callback
                                        )
sim_time = time() - start
print(f"\nTime {sim_time:2.2f} s; Iterations {iterations}; Time per iteration {sim_time / iterations:.4f} s",
      f"Residual norm {residual_norm:.2e}")

# plot the field
pixel_size = 0.25  # Pixel size in micrometers
extent = np.array([0, n_size[0], n_size[1], 0]) * pixel_size
u = normalize(np.abs(u[:, :, u.shape[2] // 2].T))
plt.imshow(u, cmap="inferno", extent=extent, norm=colors.LogNorm())
plt.xlabel(r"$x~(\mu m)$")
plt.ylabel(r"$y~(\mu m)$")
cbar = plt.colorbar(fraction=0.046, pad=0.04)
cbar.ax.set_title(r"$|E|$")
plt.title(f"2D slice of |E| at z/2")
plt.tight_layout()
plt.show()
plt.close('all')

