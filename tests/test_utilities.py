import numpy as np
import pytest

from wavesim.engine import combine, edges, pad, NumpyArray, shape_like, BlockArray, block_edges
from wavesim.utilities import add_absorbing_boundaries, construct_source
from . import all_close, random_vector

"""Test of the utility functions."""


@pytest.mark.parametrize("size", [(5, 4, 6), (7, 15, 32), (3, 5, 6)])
@pytest.mark.parametrize("n_domains", [(1, 2, 3), (3, 3, 3), (2, 4, 1)])
def test_partition_combine(size: shape_like, n_domains: shape_like):
    x = random_vector(size)

    partitions = BlockArray(x, n_domains=n_domains)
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
    partitions_sub1 = BlockArray(x_sub, n_domains=n_domains)
    assert partitions_sub1.blocks.shape == n_domains
    assert partitions_sub1.shape == x_sub.shape

    partitions_sub2 = BlockArray(x, n_domains=n_domains)[width:, width:-width, width:]
    assert partitions_sub2.shape == x_sub.shape
    assert all_close(partitions_sub1, partitions_sub2)


@pytest.mark.parametrize("n_domains", [(0, 0, 0), (4, 3, 3)])
def test_partition_with_invalid_input(n_domains: shape_like):
    array = random_vector((3, 3, 3))
    with pytest.raises(ValueError):
        BlockArray(array, n_domains=n_domains)


def test_edges():
    x = random_vector((5, 4, 6))
    widths = ((1, 1), (0, 0), (2, 3))
    edges_ = edges(x, widths)
    for d, e in enumerate(edges_):
        for side in range(2):
            w = widths[d][side]
            slices = [slice(None)] * x.ndim
            slices[d] = (slice(-w, None) if w != 0 else slice(-1, -1)) if side == 1 else slice(None, w)
            shape = [5, 4, 6]
            shape[d] = w
            assert e[side].shape == tuple(shape)
            assert all_close(e[side], x[slices])


def test_block_edges():
    x = random_vector((8, 4, 6))
    bx = BlockArray(x, boundaries=[(2,), (), (1, 3)], copy=True)
    assert bx.blocks.shape == (2, 1, 3)
    widths = ((1, 2), (0, 0), (1, 1))
    edges_ = block_edges(bx, widths)
    assert edges_.shape == (2, 1, 3, 3, 2)
    assert all_close(edges_[0, 0, 0, 0, 0], x[:1, :, 0:1])
    assert all_close(edges_[0, 0, 0, 0, 1], x[:2, :, 0:1])
    assert all_close(edges_[1, 0, 0, 0, 0], x[2:3, :, 0:1])
    assert all_close(edges_[1, 0, 0, 0, 1], x[-2:, :, 0:1])
    assert edges_[0, 0, 0, 1, 0].shape == (2, 0, 1)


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
    assert result.shape == tuple(permittivity.shape + np.sum(boundary_widths, axis=1))
    p = result.gather()
    assert np.all(p.imag >= 0)
    assert 0.8 * strength < p.imag.max() < strength


@pytest.mark.parametrize("shape", [None, (1, 1, 1), (3, 4, 5)])
def test_construct_source_point(shape):
    source = construct_source('point', shape)
    assert source.shape == (1, 1, 1)
    assert np.all(source == 1.0)


@pytest.mark.parametrize("shape", [(1, 4, 5),  # 2D source in YZ plane
                                   (3, 1, 5),  # 2D source in XZ plane
                                   (3, 4, 1),  # 2D source in XY plane
                                   (3, 1, 1),  # 1D source in X direction
                                   (1, 4, 1),  # 1D source in Y direction
                                   (1, 1, 5)]) # 1D source in Z direction
@pytest.mark.parametrize("source_type", ['plane_wave', 'gaussian_beam'])
def test_construct_source(source_type, shape):
    source = construct_source(source_type, shape)
    assert source.shape == shape
    if source_type == 'plane_wave':
        assert np.all(source == 1.0)
    elif source_type == 'gaussian_beam':
        # Check that the center is maximum and the edges are minimum
        center = tuple(s // 2 for s in shape)
        assert np.all(source[center] == source.max())
        assert np.all(source[0, 0, 0] == source.min())
        assert np.all(source[-1, -1, -1] == source.min())
        assert np.all(source[0, 0, -1] == source.min())
        assert np.all(source[-1, -1, 0] == source.min())
        assert np.all(source[0, -1, 0] == source.min())
        assert np.all(source[-1, 0, 0] == source.min())
        assert np.all(source[0, -1, -1] == source.min())
        assert np.all(source[-1, 0, -1] == source.min())


@pytest.mark.parametrize("source_type", ['plane_wave', 'gaussian_beam'])
@pytest.mark.parametrize("shape", [(1, 1, 1), (3, 4, 5)])
def test_construct_source_invalid_shape(source_type, shape):
    with pytest.raises(IndexError):
        construct_source(source_type, shape)


def test_construct_source_invalid_type():
    shape = (1, 4, 5)
    with pytest.raises(ValueError):
        construct_source('invalid_source_type', shape)
