"""
Run Helmholtz example
=====================
Example script to run a simulation of a point source in a random refractive index map using the Helmholtz equation.
"""

import os
import sys

import numpy as np
import cupy as cp
from cupy.cuda.runtime import profilerStart, profilerStop
from time import time
from scipy.fft import fftn, ifftn, fftshift
import matplotlib.pyplot as plt
from matplotlib import colors

sys.path.append(".")
from wavesim.engine import BlockArray, CupyArray, NumpyArray
from __init__ import random_permittivity, construct_source
from wavesim.helmholtzdomain import HelmholtzDomain
from wavesim.iteration import preconditioned_richardson
from wavesim.utilities import add_absorbing_boundaries, normalize

os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
os.environ["TORCH_USE_CUDA_DSA"] = "1"
if os.path.basename(os.getcwd()) == "examples":
    os.chdir("..")

# generate a refractive index map
sim_size = 50 * np.array([1, 1, 1])  # Simulation size in micrometers
periodic = (False, True, True)
wavelength = 1.0  # Wavelength in micrometers
pixel_size = wavelength / 4  # Pixel size in wavelength units
boundary_wavelengths = 10  # Boundary width in wavelengths
boundary_width = int(boundary_wavelengths * wavelength / pixel_size)  # Boundary width in pixels
boundary_widths = np.full((3, 2), boundary_width, dtype=np.int32)
boundary_widths[np.array(periodic)] = 0
n_dims = len(sim_size.squeeze())  # Number of dimensions

# Size of the simulation domain
n_size = sim_size * wavelength / pixel_size  # Size of the simulation domain in pixels
n_size = tuple(n_size.astype(int))  # Convert to integer for indexing

permittivity = random_permittivity(n_size)
permittivity = add_absorbing_boundaries(permittivity, boundary_widths, strength=1.0)
factory = CupyArray  # NumpyArray for CPU, CupyArray for GPU acceleration
permittivity = factory(permittivity)

# construct a source (point, plane wave, or Gaussian beam)
source = construct_source(source_type='point', at=np.asarray(permittivity.shape) // 2, shape=permittivity.shape)
# source = construct_source(source_type='plane_wave', at=np.asarray(boundary_widths[:, 0]), shape=permittivity.shape, factory=factory)
# source = construct_source(source_type='gaussian_beam', at=np.asarray(boundary_widths[:, 0]), shape=permittivity.shape, factory=factory)

n_domains = None  # number of domains in each direction
if n_domains is not None:
    permittivity = BlockArray(permittivity, n_domains=n_domains, factories=factory)
else:
    n_domains = (1, 1, 1)  # Only used for the file name
domain = HelmholtzDomain(permittivity=permittivity, periodic=periodic, wavelength=wavelength, pixel_size=pixel_size)

start = time()
profilerStart()
u, iterations, residual_norm = preconditioned_richardson(domain, source, max_iterations=1000)
profilerStop()
end = time() - start
print(f"\nTime {end:2.2f} s; Iterations {iterations}; Residual norm {residual_norm:.3e}")

# %% Postprocessing

file_name = "./logs/size"
for i in range(n_dims):
    file_name += f"{n_size[i]}_"
file_name += f"bw{boundary_width}_domains"
for i in range(n_dims):
    file_name += f"{n_domains[i]}"

output = (
    f"Size {n_size}; Boundaries {boundary_width}; Domains {n_domains}; "
    + f"Time {end:2.2f} s; Iterations {iterations}; Residual norm {residual_norm:.3e} \n"
)
if not os.path.exists("logs"):
    os.makedirs("logs")
with open("logs/output.txt", "a") as file:
    file.write(output)

# %% crop and save the field
u = u.squeeze()[*([slice(boundary_width, -boundary_width)] * n_dims)]
np.savez_compressed(f"{file_name}.npz", u=u)  # save the field

# %% plot the field
extent = np.array([0, n_size[0], n_size[1], 0]) * pixel_size
u = normalize(np.abs(u[:, :, u.shape[2] // 2].T))
plt.imshow(u, cmap="hot_r", extent=extent, norm=colors.LogNorm())
plt.xlabel(r"$x~(\mu m)$")
plt.ylabel(r"$y~(\mu m)$")
cbar = plt.colorbar(fraction=0.046, pad=0.04)
cbar.ax.set_title(r"$|E|$")
plt.tight_layout()
plt.savefig(f"{file_name}.pdf", bbox_inches="tight", pad_inches=0.03, dpi=300)
plt.show()
plt.close('all')
