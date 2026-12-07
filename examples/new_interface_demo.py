"""
Example to demonstrate new interface
====================================
Example to compute the refraction/reflection of a plagaussian beam incident on a glass slab
This example demonstrates concepts to be included in the new interface, such as:
- defining a permittivity map using a callback function that takes coordinates as input
- using units of measure
- simplified interface for gaussian and point sources
- simplified 'solve' function interface
- using monitors to compute reflected and transmitted fields and powers
- integrating the total flux through a monitor
- changing wavelength of an exiting Helmholtz object
- 1-D and 2-D solvers (without the need for signleton dimensions)
=========================================================================
"""

import numpy as np
from wavesim import Medium, Helmholtz, NumpyBackend, solve, sources
from wavesim import unit

# Parameters
wavelength = 0.5 * unit.um
pixel_size = wavelength / 4
sim_size = (100 * unit.um, 100 * unit.um)
slab_start = 40 * unit.um
slab_end = 60 * unit.um


# set up permittivity map using a callback function that takes coordinates as input
def construct_permittivity(coordinates, slices) -> np.ndarray:
    """Construct a permittivity map for the simulation."""
    return np.where(np.logical_and(slab_start <= coordinates[0], coordinates[0] < slab_end), 1.5**2, 1.0)


# create a backend (telling wavesim to use numpy with single precision floats for computations)
# and a medium object that describes the simulation domain and boundary conditions.
backend = NumpyBackend(np.float32)
medium = Medium(
    permittivity=construct_permittivity,
    shape=sim_size,
    pixel_size=pixel_size,
    backend=backend,
    boundary_widths=4 * wavelength,
    periodic=(False, True),
)
helmholtz = Helmholtz(permittivity=medium, wavelength=wavelength)

# create a gaussian source with a phase gradient to simulate an oblique incidence
# the source is placed at the left side [0,:] of the simulation domain, with the center offset by 50 um in the y-direction
source = sources.gaussian(
    medium=medium,
    side=[-1, 0],
    offset=[50 * unit.um],
    waist=10 * wavelength,
    phase_gradient=[
        20 * np.pi * unit.rad / medium.full_size[0],
    ],
)

# Run the wavesim iteration and get the computed field only in transmission and reflection
# The reflection monitor is placed at a distance of 1 wavelength from the left boundary of the simulation domain to avoid
# overlapping the source region.
# The solve function checks if the monitors and sources overlap and gives a warning if they do.
monitors = [
    Monitor(medium, side=[1, 0, 0], name="transmission"),
    Monitor(medium, side=[-1, 0, 0], margin=wavelength, name="reflection"),
]
result = solve(helmholtz, source, monitors=monitors)
reflected_field = result.monitors["reflection"].field
transmitted_field = result.monitors["transmission"].field
reflected_power = result.monitors["reflection"].power
transmitted_power = result.monitors["transmission"].power

print(f""""
    Transmission coefficient (from source power) \t{transmitted_power / source.power:.4f}
    Transmission coefficient (from total power) \t{transmitted_power / (transmitted_power + reflected_power):.4f} 
    Time \t{result.total_time:2.2f} s
    Iterations \t{result.iterations}
    Time per iteration \t{result.median_time_per_iteration:.4f} s
    Residual norm \t{result.residual_norm:.2e}
    """)


# Run the simulation again with a different source and different wavelength
source2 = sources.point_source(at=("center", "center"), medium=medium, amplitude=2.0)
helmholtz.wavelength = 0.6 * unit.um
result2 = solve(helmholtz, source2)  # no monitors, returns full field
total_field = result2.field
