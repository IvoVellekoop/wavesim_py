"""
Run Helmholtz example
=====================
Example script to run a simulation of a point source in a 
random refractive index map using the Helmholtz equation.
"""

from typing import Sequence
import numpy as np
from time import time

from simulate import simulate_advanced
from __init__ import random_permittivity, plot_computed
from wavesim.utilities import construct_source

#indicative materials. Optical refractive index at 1um (unless otherwise specified)
material_ITO = np.complex64(1.3061 + 0.012939j) # In2O3-SnO2 (Indium tin oxide, ITO)
material_PVP = np.complex64(1.5184 + 0.0011681j)  # PVP - Polyvinylpyrrolidone (a plastic)
material_Si  = np.complex64(3.5750 + 0.00049020j)  # Silicon
# 2.8954 + 2.9179j  # Iron (at wavelength = 0.532 um)
material_Fe  = np.complex64(2.9277 + 3.8315j) # Iron
material_Au  = np.complex64(0.22769 + 6.4731j)  # Gold 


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

    # Stop the loop if iteration exceeds 6000
    if iteration > 6000:
        return False

    return True

def ortho_shape_with_permittivity(shape: Sequence[int], 
                                  centerN: Sequence[float], sizeN: Sequence[float],
                                  material: np.complex64,
                                  background: np.complex64 = np.complex64(1+0j)) -> np.ndarray:
    """
    Create a 3D NumPy array of complex64 with shape dimensions to define the permitivity distribution of the model. 
    The whole area is filled with backround refractive index value, and the specified region is filled with 
    the refractive index value of the material. The returned array contains the permittivity (refractive index squared).

    Args:
        shape (Sequence[int]): Shape of the 3D array.        
        centerN (Sequence[int]): Center of the filled region (x, y, z) as normalized coordinates (0-1).
        sizeN (Sequence[int]): Size of the filled region (dx, dy, dz) as normalized coordinates (0-1).
        size (Sequence[int]): Size of the filled region (dx, dy, dz).
        material (np.complex64): The Refractive index value of the material of the filled region.        
        background (np.complex64): The Refractive index value of the background of the filled region.        
    Returns:
        np.ndarray: 3D array with permittivity distribution.
    """
    
    center = np.floor([centerN[0] * shape[0], centerN[1] * shape[1], centerN[2] * shape[2] ]).astype(int)
    size =   np.floor([sizeN[0] * shape[0], sizeN[1] * shape[1], sizeN[2] * shape[2] ]).astype(int) 

    # Create a 3D NumPy array of complex64 with shape dimensions, filled with 1+0j
    model = np.full(shape, fill_value=np.complex64(1+0j), dtype=np.complex64)

    # Calculate the start and end indices for the filled region
    start_x = max(center[0] - size[0] // 2, 0)
    start_y = max(center[1] - size[1] // 2, 0)
    start_z = max(center[2] - size[2] // 2, 0)

    end_x = min(start_x + size[0], shape[0])
    end_y = min(start_y + size[1], shape[1])
    end_z = min(start_z + size[2], shape[2])

    # Ensure indices are within bounds
    start_x = max(0, start_x)
    start_y = max(0, start_y)
    start_z = max(0, start_z)

    end_x = min(shape[0], end_x)
    end_y = min(shape[1], end_y)
    end_z = min(shape[2], end_z)

    # Fill the specified region with the refractive index value
    model[start_x:end_x, start_y:end_y, start_z:end_z] = material
    model = model ** 2  # Square the refractive index to get the permittivity
    return model

# Parameters
wavelength = 1.0  # Wavelength in micrometers
pixel_size = wavelength / 4  # Pixel size in wavelength units. Devided by 3x the max of the absolute to refractive index
periodic = (False, False, False)
boundary_wavelengths = 5  # Boundary width in wavelengths

# Size of the simulation domain
sim_size = 10 * np.array([2, 3, 4])  # Simulation size in micrometers
n_size = sim_size * wavelength / pixel_size  # Size of the simulation domain in pixels
n_size = tuple(n_size.astype(int))  # Convert to integer for indexing

# Create permittivity map with orthogonal shapes or a random medium

#Create  3D orthogonal blocks that consist of different materials
permittivity = ortho_shape_with_permittivity(n_size, centerN = [0.5, 0.2, 0.5], sizeN = [0.5, 0.2, 0.5], material = material_PVP)
#permittivity = ortho_shape_with_permittivity(n_size, centerN = [0.5, 0.4, 0.5], sizeN = [0.5, 0.2, 0.5], material = material_Si)

# or just use a random medium
#permittivity = random_permittivity(n_size)

# Sources term. A list of different sample sources at different locations is prepared. One or more can be combined in the simulation.
sourceList =[]
point_source = construct_source('point', (1, 1, 1))  # Point source
gaussian_source = construct_source('gaussian_beam', (n_size[0], 1, n_size[2]))  # Gaussian beam in XZ plane at Y start

# append the sources you want to use in the simulation
sourceList.append( (point_source, np.asarray(permittivity.shape) // 2 ) ) # Point source in the center of the domain
#sourceList.append( (gaussian_source, [0,0,0] ) ) # Gaussian beam in XZ plane at Y start 
#sourceList.append( (gaussian_source, [0,permittivity.shape[1]//2,0]) ) # Gaussian beam in XZ plane at Y middle
#sourceList.append( (gaussian_source, [0,permittivity.shape[1],0]) ) # Gaussian beam in XZ plane at Y end

# Run the wavesim iteration and get the computed field
start = time()
u, iterations, residual_norm = simulate_advanced(permittivity=permittivity,
                                        sources=sourceList,
                                        wavelength=wavelength,
                                        pixel_size=pixel_size,
                                        periodic=periodic,
                                        boundary_wavelengths=boundary_wavelengths,
                                        n_domains=None,
                                        callback=simulation_callback,
                                        )
sim_time = time() - start
print(f"Time {sim_time:2.2f} s; Iterations {iterations}; Time per iteration {sim_time / iterations:.4f} s")
print(f"(Residual norm {residual_norm:.2e})")

plot_computed(u, n_size, pixel_size)
