""" Tests to validate the inputs to the simulate and simulate_advanced functions"""

import pytest
import cupy as cp
import numpy as np
from random import choice

from wavesim.simulate import simulate, simulate_advanced
from . import random_permittivity


@pytest.mark.parametrize(
    "n_size",
    [
        (50, 1),
        (50, 50),
        (1, 50)
    ],
)
def test_permittivity_shape(n_size: tuple[int, ...]):
    """Test for permittivity shape. The function should raise an error if the permittivity shape is not valid."""
    # Parameters
    wavelength = 1.0  # wavelength in micrometer (um)
    pixel_size = wavelength / 4  # pixel size in wavelength units

    # Create permittivity map with invalid shape
    permittivity = random_permittivity(n_size)

    # Run the wavesim iteration and get the computed field
    with pytest.raises(ValueError):
        simulate(permittivity=permittivity, 
                 sources=[ ('point', [0, 0, 0], None) ],
                 wavelength=wavelength, 
                 pixel_size=pixel_size
                 )[0]


@pytest.mark.parametrize(
    "permittivity_type",
    [
        "list",
        "tuple",
        "cupy",
    ]
)
def test_permittivity_type(permittivity_type: str):
    """Test for permittivity type. The function should raise an error if the permittivity type is not valid, i.e. not np.ndarray or NumpyArray."""
    # Parameters
    wavelength = 1.0  # wavelength in micrometer (um)
    pixel_size = wavelength / 3  # pixel size in wavelength units
    boundary_wavelengths = 2  # boundary width in wavelengths

    # Create permittivity map with invalid type (not a numpy array)
    permittivity = random_permittivity((5, 42, 13))
    if permittivity_type == "list":
        permittivity = permittivity.d.tolist()
    elif permittivity_type == "tuple":
        permittivity = tuple(map(tuple, permittivity.d))
    elif permittivity_type == "cupy":
        permittivity = cp.asarray(permittivity.d)
    
    # Run the wavesim iteration and get the computed field
    with pytest.raises(TypeError):
        simulate(permittivity=permittivity, 
                 sources=[ ('point', [0, 0, 0], None) ],
                 wavelength=wavelength, 
                 pixel_size=pixel_size, 
                 boundary_wavelengths=boundary_wavelengths,
                 max_iterations=1
                 )[0]


valid_source_types = ['point', 'plane_wave', 'gaussian_beam']  
valid_source_positions = [[0, 0, 0], [4, 5, 6],
                          [0, 0, 0, 0], [1, 0, 0, 0], [2, 0, 0, 0],
                          [0, 4, 5, 6], [1, 4, 5, 6], [2, 4, 5, 6]
                         ]
valid_source_shapes = [(3, 4, 1),  # 2D source in XY plane
                       (1, 4, 5),  # 2D source in YZ plane
                       (3, 1, 5),  # 2D source in XZ plane
                       (3, 1, 1),  # 1D source in X direction
                       (1, 4, 1),  # 1D source in Y direction
                       (1, 1, 5)  # 1D source in Z direction
                      ]

invalid_source_positions = [[0, 0], [1, 2],  # not a list of 3D coordinates
                            [13, 1, 4]]  # out of bounds
invalid_source_shapes = [(0, 0), (1, 2),  # not a list of 3D coordinates -> IndexError for simulate(), ValueError for simulate_advanced()
                         (13, 1, 4), (2, 50, 1), (2, 1, 25),  # out of bounds (larger than permittivty shape) -> ValueError for simulate() and simulate_advanced()
                         (1, 1, 1), (2, 3, 4)]  # not in a 2D plane (for plane_wave and gaussian_beam) -> IndexError for simulate(), no error, so skip test, for simulate_advanced() (sources can be 3D or not in a 2D plane)


def src():
    """Choose a random valid source type from the predefined list."""
    return choice(valid_source_types)


def src_():
    """Choose a random valid source type from the predefined list, excluding 'point'."""
    return choice(valid_source_types[1:])  # 'plane_wave' or 'gaussian_beam'


def pos_shape():
    """Choose a random valid source position and shape from the predefined lists."""
    return choice(valid_source_positions), choice(valid_source_shapes)


def ipos_shape():
    """Choose a random invalid source position and valid source shape from the predefined lists."""
    return choice(invalid_source_positions), choice(valid_source_shapes)


def pos_ishape(i, j):
    """Choose a random valid source position and invalid source shape from the predefined lists, 
    the latter within the given index range."""
    return choice(valid_source_positions), choice(invalid_source_shapes[i:j])


@pytest.mark.parametrize(
    "sources", 
    [
        [ ('invalid_source_type', *pos_shape()) ], 
        [ ('invalid_source_type', *pos_shape()), ('invalid_source_type', *pos_shape()) ],
        [ ('point', *pos_shape()), ('invalid_source_type', *pos_shape()) ], 
        [ ('plane_wave', *pos_shape()), ('invalid_source_type', *pos_shape()) ], 
        [ ('gaussian_beam', *pos_shape()), ('invalid_source_type', *pos_shape()) ], 
        [ ('invalid_source_type', *pos_shape()), ('invalid_source_type', *pos_shape()), ('invalid_source_type', *pos_shape()) ], 
        [ ('point', *pos_shape()), ('plane_wave', *pos_shape()), ('invalid_source_type', *pos_shape()) ], 
        [ ('plane_wave', *pos_shape()), ('gaussian_beam', *pos_shape()), ('invalid_source_type', *pos_shape()) ], 
        [ ('gaussian_beam', *pos_shape()), ('point', *pos_shape()), ('invalid_source_type', *pos_shape()) ],
    ]
)
def test_source_invalid_type(sources):
    """Test for source type(s). The function should raise an error if any source type(s) are invalid."""
    # Parameters
    wavelength = 1.0  # wavelength in micrometer (um)
    pixel_size = wavelength / 3  # pixel size in wavelength units
    boundary_wavelengths = 2  # boundary width in wavelengths

    # Create permittivity map
    permittivity = random_permittivity((5, 42, 13))

    # Run the wavesim iteration and get the computed field
    with pytest.raises(ValueError):
        simulate(permittivity=permittivity, 
                 sources=sources,
                 wavelength=wavelength, 
                 pixel_size=pixel_size, 
                 boundary_wavelengths=boundary_wavelengths,
                 max_iterations=1
                 )[0]


@pytest.mark.parametrize(
    "sources", 
    [
        [ ('point', *ipos_shape()) ],  # 1 source
        [ ('plane_wave', *ipos_shape()) ], 
        [ ('gaussian_beam', *ipos_shape()) ], 
        [ ('point', *ipos_shape()), (src(), *ipos_shape()) ], # 2 sources
        [ ('plane_wave', *ipos_shape()), (src(), *ipos_shape()) ], 
        [ ('gaussian_beam', *ipos_shape()), (src(), *ipos_shape()) ], 
        [ (src(), *ipos_shape()), (src(), *ipos_shape()) ], 
        [ ('point', *ipos_shape()), (src(), *ipos_shape()), (src(), *ipos_shape()) ],  # 3 sources
        [ ('plane_wave', *ipos_shape()), (src(), *ipos_shape()), (src(), *ipos_shape()) ], 
        [ ('gaussian_beam', *ipos_shape()), (src(), *ipos_shape()), (src(), *ipos_shape()) ], 
        [ (src(), *ipos_shape()), (src(), *ipos_shape()), (src(), *ipos_shape()) ],
        [ ('point', *ipos_shape()), (src(), *ipos_shape()), (src(), *ipos_shape()), (src(), *ipos_shape()) ],  # 4 sources
        [ ('plane_wave', *ipos_shape()), (src(), *ipos_shape()), (src(), *ipos_shape()), (src(), *ipos_shape()) ], 
        [ ('gaussian_beam', *ipos_shape()), (src(), *ipos_shape()), (src(), *ipos_shape()), (src(), *ipos_shape()) ], 
        [ (src(), *ipos_shape()), (src(), *ipos_shape()), (src(), *ipos_shape()), (src(), *ipos_shape()) ] 
    ]
)
def test_source_invalid_position(sources):
    """Test for source position. The function should raise an error if the source position(s) are not valid."""
    # Parameters
    wavelength = 1.0  # wavelength in micrometer (um)
    pixel_size = wavelength / 3  # pixel size in wavelength units
    boundary_wavelengths = 2  # boundary width in wavelengths

    # Create permittivity map
    permittivity = random_permittivity((5, 42, 13))

    # Run the wavesim iteration and get the computed field
    with pytest.raises(ValueError):
        simulate(permittivity=permittivity, 
                 sources=sources,
                 wavelength=wavelength, 
                 pixel_size=pixel_size, 
                 boundary_wavelengths=boundary_wavelengths,
                 max_iterations=1
                 )[0]

    with pytest.raises(ValueError):
        sources_ = [ (np.random.randn(*i[2]), i[1]) for i in sources ]
        simulate_advanced(permittivity=permittivity, 
                          sources=sources_,
                          wavelength=wavelength, 
                          pixel_size=pixel_size, 
                          boundary_wavelengths=boundary_wavelengths, 
                          max_iterations=1
                          )[0]


@pytest.mark.parametrize(
    "sources",
    [
        [ 'plane_wave' ],  # 1 source
        [ 'gaussian_beam' ], 
        [ src_(), src_() ], # 2 sources
        [ 'plane_wave', src_() ], 
        [ 'gaussian_beam', src_() ], 
        [ src_(), src_(), src_() ],  # 3 sources
        [ 'plane_wave', src_(), src_() ], 
        [ 'gaussian_beam', src_(), src_() ], 
        [ src_(), src_(), src_(), src_() ],  # 4 sources
        [ 'plane_wave', src_(), src_(), src_() ], 
        [ 'gaussian_beam', src_(), src_(), src_() ]
    ]
)
@pytest.mark.parametrize(
    "ij",  # index range for invalid source shape
    [
        (0, 2),  # not a list of 3D coordinates -> IndexError for simulate(), ValueError for simulate_advanced()
        (2, 5),  # out of bounds (larger than permittivty shape) -> ValueError for simulate() and simulate_advanced()
        (5, -1)  # not in a 2D plane (for plane_wave and gaussian_beam) -> IndexError for simulate(), no error, so skip test, for simulate_advanced() (sources can be 3D or not in a 2D plane)
    ]
)
def test_source_invalid_shape(sources, ij):
    """Test for source shape. The function should raise an error if the source shape(s) are not valid."""
    # Parameters
    wavelength = 1.0  # wavelength in micrometer (um)
    pixel_size = wavelength / 3  # pixel size in wavelength units
    boundary_wavelengths = 2  # boundary width in wavelengths

    # Create permittivity map
    permittivity = random_permittivity((5, 42, 13))

    # Run the wavesim iteration and get the computed field
    error = ValueError if ij[0] == 2 else IndexError
    sources_ = [ (src, *pos_ishape(*ij)) for src in sources ]
    with pytest.raises(error):
        simulate(permittivity=permittivity, 
                 sources=sources_,
                 wavelength=wavelength, 
                 pixel_size=pixel_size, 
                 boundary_wavelengths=boundary_wavelengths,
                 max_iterations=1
                 )[0]

    # Run the wavesim iteration and get the computed field
    if ij[0] == 5:
        pytest.skip("simulate_advanced() allows 3D sources or sources not in a 2D plane")
    error_adv = ValueError
    with pytest.raises(error_adv):
        # sources_ = [ (np.random.randn(*i[2]), i[1]) for i in sources ]
        pos_ishape_list = [ pos_ishape(*ij) for src in sources ]
        sources_ = [ (np.random.randn(*shp), pos) for pos, shp in pos_ishape_list]
        simulate_advanced(permittivity=permittivity, 
                          sources=sources_,
                          wavelength=wavelength, 
                          pixel_size=pixel_size, 
                          boundary_wavelengths=boundary_wavelengths, 
                          max_iterations=1
                          )[0]
