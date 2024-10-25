import numpy as np
import pytest

from wavesim.functions import partition, combine, edges, pad
from wavesim.numpyarray import NumpyArray
from wavesim.utilities import add_absorbing_boundaries
from . import all_close, random_permittivity
from . import random_vector
import matplotlib.pyplot as plt
from wavesim.index_utils import shape_like

"""Test of the utility functions."""


@pytest.mark.parametrize("size", [(5, 4, 6), (7, 15, 32), (3, 5, 6)])
@pytest.mark.parametrize("n_domains", [(1, 2, 3), (3, 3, 3), (2, 4, 1)])
def test_partition_combine(size: shape_like, n_domains: shape_like):
    x = random_vector(size)

    partitions = partition(x, n_domains)
    combined = combine(partitions)
    assert all_close(combined, x)
    assert partitions.blocks.shape == n_domains


@pytest.mark.parametrize("size", [(17, 15, 32), (13, 26, 11)])
@pytest.mark.parametrize("n_domains", [(2, 5, 3)])
@pytest.mark.parametrize("width", [1, 5])
def test_partition_slice(size: shape_like, n_domains: shape_like, width: int):
    # combining slicing and partitioning
    x = random_vector(size)
    x_sub = x[width:, width:-width, width:]
    partitions_sub1 = partition(x_sub, n_domains)
    assert partitions_sub1.blocks.shape == n_domains
    assert partitions_sub1.shape == x_sub.shape

    partitions_sub2 = partition(x, n_domains)[width:, width:-width, width:]
    assert partitions_sub2.shape == x_sub.shape
    assert all_close(partitions_sub1, partitions_sub2)


@pytest.mark.parametrize("n_domains", [(0, 0, 0), (4, 3, 3)])
def test_partition_with_invalid_input(n_domains: shape_like):
    array = random_vector((3, 3, 3))
    with pytest.raises(ValueError):
        partition(array, n_domains)


def test_edges():
    x = random_vector((5, 4, 6))
    widths = ((1, 1), (2, 2), (2, 3))
    edges_ = edges(x, widths)
    for d, width in enumerate(widths):
        zero_slices = (slice(None),) * d
        assert all_close(edges_[2 * d], x[(*zero_slices, np.s_[: width[0]])])
        assert all_close(edges_[2 * d + 1], x[(*zero_slices, np.s_[-width[1] :])])


def test_pad():
    x = random_vector((5, 4, 6))
    widths = [(1, 2), (0, 0), (3, 1)]
    padded = pad(x, widths)
    assert padded.shape == tuple(x.shape[d] + sum(w) for d, w in enumerate(widths))


@pytest.mark.parametrize(
    " boundary_widths, strength",
    [
        (5, 0.5),
        (((3, 2), (2, 1), (1, 6)), 0.5),
    ],
)
def test_add_absorbing_boundaries(boundary_widths, strength):
    permittivity = NumpyArray(np.ones((4, 4, 4)))
    result = add_absorbing_boundaries(permittivity, boundary_widths, strength)
    if isinstance(boundary_widths, int):
        boundary_widths = ((boundary_widths, boundary_widths),) * 3
    assert result.shape == permittivity.shape + np.sum(boundary_widths, axis=1)
    p = result.gather()
    plt.subplot(1, 2, 1)
    plt.imshow(p.real[:, :, p.shape[2] // 2])
    plt.subplot(1, 2, 2)
    plt.imshow(p.imag[:, :, p.shape[2] // 2])
    plt.show()
    assert np.all(p.imag >= 0)
    assert 0.8 * strength < p.imag.max() < strength


@pytest.mark.parametrize(
    "permittivity, boundary_widths, strength",
    [
        (np.ones((5, 5, 5)), (1, 2, 3), 0.5),
        (np.ones((5, 5, 5)), ((1, 2), (2, 1)), 0.5),
        (np.ones((5, 5, 5)), ((1, 2), (2, 1), (1, 1, 1)), 0.5),
    ],
)
def test_add_absorbing_boundaries_invalid_boundary_widths(permittivity, boundary_widths, strength):
    with pytest.raises(ValueError):
        add_absorbing_boundaries(permittivity, boundary_widths, strength)


@pytest.mark.parametrize(
    "permittivity, boundary_widths, strength", [(np.ones((5, 5)), 1, 0.5), (np.ones((5, 5, 5, 5)), 1, 0.5)]
)
def test_add_absorbing_boundaries_invalid_dimensions(permittivity, boundary_widths, strength):
    with pytest.raises(ValueError):
        add_absorbing_boundaries(permittivity, boundary_widths, strength)


@pytest.mark.parametrize(
    "x, min_val, max_val, a, b, expected",
    [
        (np.array([1, 2, 3]), None, None, 0, 1, np.array([0, 0.5, 1])),
        (np.array([1, 2, 3]), 1, 3, 0, 1, np.array([0, 0.5, 1])),
        (np.array([1, 2, 3]), 1, 3, -1, 1, np.array([-1, 0, 1])),
        (np.array([1, 2, 3]), 1, 3, 1, 2, np.array([1, 1.5, 2])),
    ],
)
def test_normalize(x, min_val, max_val, a, b, expected):
    result = normalize(x, min_val, max_val, a, b)
    assert np.allclose(result, expected)
