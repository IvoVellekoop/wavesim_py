import numpy as np
import pytest

from wavesim.functions import partition, combine, edges, pad
from . import all_close
from . import random_vector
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
