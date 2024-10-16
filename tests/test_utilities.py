import pytest

from wavesim.functions import partition, combine
from . import allclose
from . import random_vector
from wavesim.array import shape_type

"""Test of the utility functions."""


@pytest.mark.parametrize("size", [(5, 4, 6), (7, 15, 32), (3, 5, 6)])
@pytest.mark.parametrize("n_domains", [(1, 2, 3), (3, 3, 3), (2, 4, 1)])
def test_partition_combine(size: shape_type, n_domains: shape_type):
    x = random_vector(size)

    partitions = partition(x, n_domains)
    combined = combine(partitions)
    assert allclose(combined, x)
    assert partitions.blocks.shape == n_domains


@pytest.mark.parametrize("n_domains", [(0, 0, 0), (4, 3, 3)])
def test_partition_with_invalid_input(n_domains):
    array = torch.randn((3, 3, 3), dtype=torch.complex64)
    with pytest.raises(ValueError):
        partition(array, n_domains)
