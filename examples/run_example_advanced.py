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

def create_ortho_with_permittivity(
        shape: Sequence[int], # Shape of the simulation domain
        shapes: Sequence[tuple[Sequence[float], Sequence[float], np.complex64]], # sequence of tuples (centerN, sizeN, material) for each shape
        background: np.complex64 = np.complex64(1+0j) # background refractive index value
        ) -> np.ndarray:
    """
    Create a NumPy array of complex64 with shape dimensions to define the permittivity distribution of the model.
    The whole area is filled with the background refractive index value, and the specified regions are filled with
    the refractive index values of the materials. Ensures that the shapes do not overlap. Handles 1D, 2D, and 3D shapes.

    Args:
        shape (Sequence[int]): Shape of the array (1D, 2D, or 3D).
        shapes (Sequence[tuple[Sequence[float], Sequence[float], np.complex64]]):
            Sequence of tuples where each tuple defines (centerN, sizeN, material).
        background (np.complex64): The refractive index value of the background.

    Returns:
        np.ndarray: Array with permittivity distribution.
    """
    # Create a NumPy array of complex64 with shape dimensions, filled with the background value
    model = np.full(shape, fill_value=background, dtype=np.complex64)

    # Create a mask to track filled regions
    filled_mask = np.zeros(shape, dtype=bool)

    for centerN, sizeN, material in shapes:
        # Calculate the center and size in absolute coordinates
        center = np.floor([centerN[i] * shape[i] for i in range(len(shape))]).astype(int)
        size = np.floor([sizeN[i] * shape[i] for i in range(len(shape))]).astype(int)

        # Calculate the start and end indices for the filled region
        start = [max(center[i] - size[i] // 2, 0) for i in range(len(shape))]
        end = [min(start[i] + size[i], shape[i]) for i in range(len(shape))]

        # Ensure indices are within bounds
        start = [max(0, start[i]) for i in range(len(shape))]
        end = [min(shape[i], end[i]) for i in range(len(shape))]

        # Check for overlap with already filled regions
        slices = tuple(slice(start[i], end[i]) for i in range(len(shape)))
        if np.any(filled_mask[slices]):
            raise ValueError("Shapes in the sequence overlap. Please ensure non-overlapping shapes.")

        # Fill the specified region with the material value
        model[slices] = material

        # Update the filled mask
        filled_mask[slices] = True

    # Square the refractive index to get the permittivity
    model = model ** 2
    return model

def create_cuboids_with_permittivity(
        shape: Sequence[int], # Shape of the simulation domain
        shapes: Sequence[tuple[Sequence[float], Sequence[float], np.complex64]], # sequence of tuples (centerN, sizeN, material) for each shape
        background: np.complex64 = np.complex64(1+0j) # background refractive index value
        ) -> np.ndarray:
    """
    Create a 3D NumPy array of complex64 with shape dimensions to define the permittivity distribution of the model.
    The whole area is filled with the background refractive index value, and the specified regions are filled with
    the refractive index values of the materials. This function uses `create_ortho_with_permittivity` to handle 3D shapes.

    Args:
        shape (Sequence[int]): Shape of the 3D array.
        shapes (Sequence[tuple[Sequence[float], Sequence[float], np.complex64]]):
            Sequence of tuples where each tuple defines (centerN, sizeN, material).
        background (np.complex64): The refractive index value of the background.

    Returns:
        np.ndarray: 3D array with permittivity distribution.

    Raises:
        ValueError: If the shapes are not 3D.
    """
    # Check if the domain shape is 3D
    if len(shape) != 3:
        raise ValueError("The simulation domain must be 3D.")

    # Check if all shapes are 3D
    for centerN, sizeN, _ in shapes:
        if len(centerN) != 3 or len(sizeN) != 3:
            raise ValueError("All shapes must be 3D with center and size defined in 3 dimensions.")

    # Delegate the creation of the permittivity distribution to `create_ortho_with_permittivity`
    return create_ortho_with_permittivity(shape, shapes, background)

# Parameters
wavelength = 1.0  # Wavelength in micrometers
pixel_size = wavelength / 4  # Pixel size in wavelength units. Devided by 3x the max of the absolute to refractive index
periodic = (False, False, False)
boundary_wavelengths = 10  # Boundary width in wavelengths

# Size of the simulation domain
sim_size = 10 * np.array([2, 3, 4])  # Simulation size in micrometers
n_size = sim_size * wavelength / pixel_size  # Size of the simulation domain in pixels
n_size = tuple(n_size.astype(int))  # Convert to integer for indexing

# Create permittivity map with orthogonal shapes or a random medium

#Create  3D orthogonal blocks that consist of different materials
#permittivity = ortho_shape_with_permittivity(n_size, centerN = [0.5, 0.2, 0.5], sizeN = [0.5, 0.2, 0.5], material = material_PVP)
orthogonal_shapes = []
#orthogonal_shapes.append( ([0.5, 0.2, 0.5], [0.2, 0.2, 0.5], material_PVP) ) # PVP - Polyvinylpyrrolidone (a plastic)
orthogonal_shapes.append( ([0.5, 0.4, 0.5], [0.2, 0.2, 0.5], material_Si) ) # Silicon
permittivity = create_cuboids_with_permittivity(n_size, orthogonal_shapes) # In2O3-SnO2 (Indium tin oxide, ITO)
# or just use a random medium
#permittivity = random_permittivity(n_size)

# Sources term. A list of different sample sources at different locations is prepared. One or more can be combined in the simulation.
sourceList =[]
point_source = construct_source('point', (1, 1, 1))  # Point source
gaussian_source = construct_source('gaussian_beam', (n_size[0], 1, n_size[2]))  # Gaussian beam in XZ plane at Y start

# append the sources you want to use in the simulation
#sourceList.append( (point_source, np.asarray(permittivity.shape) // 2 ) ) # Point source in the center of the domain
sourceList.append( (gaussian_source, [0,0,0] ) ) # Gaussian beam in XZ plane at Y start 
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
