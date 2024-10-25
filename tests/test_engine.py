"""Tests the basic operations (mix, add, convolve, etc.) for the various engines"""

import numpy as np
import pytest

from wavesim.index_utils import Shape
from wavesim.multiarray import BlockArray, SparseArray
from wavesim.array import scale, mix, multiply, copy, add, subtract, lerp
from wavesim.functions import convolve, deconvolve, partition, empty_like
from wavesim.numpyarray import NumpyArray
from . import random_vector, all_close

shape = (3, 4, 5)
x = random_vector(shape).gather()
y = random_vector(shape).gather()


@pytest.fixture(params=(NumpyArray,))
def engine(request):
    engine = request.param
    return engine


@pytest.fixture(params=(NumpyArray,))
def engine2(request):
    engine2 = request.param
    return engine2


@pytest.fixture(params=(None, (1, 1, 1), (1, 1, 2), (3, 2, 1)))
def splitter(request):
    if request.param is None:
        return lambda d: d
    else:
        return lambda d: partition(d, request.param[: d.ndim])


@pytest.fixture(params=(None, (1, 1, 1), (1, 1, 2), (3, 2, 1)))
def splitter2(request):
    if request.param is None:
        return lambda d: d
    else:
        return lambda d: partition(d, request.param)


@pytest.fixture(params=("x", "y", "z"))
def xyz(engine, engine2, splitter, request):
    ax = splitter(engine(x))
    ay = engine2(y)
    if request.param == "x":
        az = ax
    elif request.param == "y":
        az = ay
    else:
        az = engine(None, shape=x.shape)
    return ax, ay, az


@pytest.mark.parametrize("case", ("same_type", "NumpyArray", "scalar", "different_dtype"))
def test_set_with_array(engine, case):
    original = engine(x)
    original_dtype = original.dtype
    original_shape = original.shape

    if case == "same_type":
        new_data = engine(y)
    elif case == "NumpyArray":
        new_data = NumpyArray(y)
    elif case == "scalar":
        new_data = 5.0
    elif case == "different_dtype":
        new_data = engine(y.astype(np.complex128))

    copy(new_data, out=original)
    odata = original.gather()
    assert all_close(odata, new_data)
    assert original.dtype == original_dtype == odata.dtype
    assert original.shape == original_shape == odata.shape


def test_allocate(engine):
    """Tests allocating new arrays and gathering back the data"""

    # assign with array value
    ax = engine(x)
    assert ax.shape == x.shape
    assert ax.pos == (0, 0, 0)
    assert all_close(x, ax)

    # assign with constant value
    ax = engine(1.0, shape=x.shape)
    assert ax.shape == x.shape
    assert ax.pos == (0, 0, 0)
    assert all_close(1.0, ax)

    with pytest.raises(ValueError):
        engine(1.0, pos=(0, 0, 0))  # missing shape

    # allocate non-initialized
    ax = engine(None, shape=x.shape)
    assert ax.shape == x.shape
    assert ax.pos == (0, 0, 0)

    # allocate with position
    ax = engine(x, shape=x.shape, pos=(1, 2, 3))
    assert ax.shape == x.shape
    assert ax.pos == (1, 2, 3)
    assert all_close(x, ax)


def test_mutable(engine):
    """Tests if the array is mutable"""
    ax = engine(x)
    ax[0] = -1
    assert all_close(ax.gather()[0], -1)


def test_add(xyz):
    """Tests adding two arrays"""
    ax, ay, az = xyz
    add(ax, ay, out=az)
    assert all_close(x + y, az)


def test_subtract(xyz):
    """Tests subtracting two arrays"""
    ax, ay, az = xyz
    subtract(ax, ay, out=az)
    assert all_close(x - y, az)


def test_multiply(xyz):
    """Tests pointwise multiplication of two arrays"""
    ax, ay, az = xyz
    multiply(ax, ay, out=az)
    assert all_close(x * y, az)


@pytest.mark.parametrize("alpha", [1.0, 0.0, 0.5, -1.0])
@pytest.mark.parametrize("beta", [1.0, 0.0, 0.5, -1.0])
def test_mix(xyz, alpha, beta):
    """Tests mixing two arrays"""
    ax, ay, az = xyz
    mix(alpha, ax, beta, ay, out=az)
    assert all_close(alpha * x + beta * y, az)


def test_lerp(xyz):
    """Tests linear interpolation betwen two arrays"""
    ax, ay, az = xyz
    for weight in (ax, ay, az):
        xx = ax.gather().copy()
        yy = ay.gather().copy()
        ww = weight.gather().copy()
        lerp(ax, ay, weight, out=az)
        assert all_close(xx + ww * (yy - xx), az)


def test_scale(xyz):
    """Tests scaling an array"""
    ax, _, az = xyz
    scale(2.0, ax, 3.0, out=az)
    assert all_close(2.0 * x + 3.0, az)


def test_convolve(xyz):
    """Tests convolving two arrays"""
    ax, ay, az = xyz
    if az is ay:
        with pytest.raises(ValueError):
            convolve(ax, ay, out=az)
    elif isinstance(az, BlockArray):
        with pytest.raises(NotImplementedError):
            convolve(ax, ay, out=az)
    else:
        convolve(ax, ay, out=az)
        correct = np.fft.ifftn(np.fft.fftn(x) * y)
        assert all_close(correct, az)


def test_deconvolve(xyz):
    """Tests convolving two arrays"""
    ax, ay, az = xyz
    if az is ay:
        with pytest.raises(ValueError):
            deconvolve(ax, ay, out=az)
    elif isinstance(az, BlockArray):
        with pytest.raises(NotImplementedError):
            convolve(ax, ay, out=az)
    else:
        deconvolve(ax, ay, out=az)
        correct = np.fft.ifftn(np.fft.fftn(x) / y)
        assert all_close(correct, az)


def test_slicing(engine):
    ax = engine(x)
    # basic slicing
    assert all_close(x, ax)
    assert all_close(x[1:], ax[1:])
    assert all_close(x[1:, 2:], ax[1:, 2:])
    assert all_close(x[1:, 2:, 3:], ax[1:, 2:, 3:])
    assert all_close(x[1:, 2:, 3:4], ax[1:, 2:, 3:4])
    assert all_close(x[:, :2], ax[:, :2])
    # assert allclose(x[1:, 2:, ::2], ax[1:, 2:, ::2])
    # assert allclose(x[1:2, 2:3, 3:4:5], ax[1:2, 2:3, 3:4:5])
    # assert allclose(x[1:2:3, 2:3:4, 3:4:5], ax[1:2:3, 2:3:4, 3:4:5])
    # assert allclose(x[0, -3:-1], ax[0, -3:-1])

    # test if slices are writable
    ax[1:, 1:2] = -2
    assert all_close(ax[1:, 1:2], -2)

    # todo: add tests for arrays with position


def test_transpose(engine, splitter):
    # test standard transpose
    array = np.random.uniform(size=(12, 14, 35))
    pos = np.array((0, 5, 7))
    axes = [1, 0, 2]
    ax = splitter(engine(array, pos=pos))
    ax_t = ax.transpose(axes=axes)
    assert all_close(ax_t.gather(), array.transpose(axes))
    assert ax_t.pos == pos[axes]

    # test adding broadcast axes during the transpose
    axes2 = [1, Shape.broadcast, 0, Shape.broadcast, 2]
    ax_t2 = ax.transpose(axes=axes2)
    assert all_close(ax_t2.gather(), np.expand_dims(array.transpose(axes), (1, 3)))


def test_transpose_with_to_and_ndim(engine, splitter):
    array = np.random.uniform(size=(12, 14, 35))
    pos = np.array((0, 5, 7))
    ax = splitter(engine(array, pos=pos))

    # Test transpose with 'to' option
    flat = np.random.uniform(size=(12,))
    aflat = splitter(engine(flat))
    ax_t = aflat.transpose(axes=0, to=2)
    assert all_close(ax_t.gather(), flat.reshape((1, 1, -1)))
    ax_t = aflat.transpose(axes=0, to=2, ndim=4)
    assert all_close(ax_t.gather(), flat.reshape((1, 1, -1, 1)))

    # Test transpose with 'ndim' option only
    ax_t = ax.transpose(axes=(0, 1, 2), ndim=4)
    assert all_close(ax_t.gather(), array.reshape((12, 14, 35, 1)))
    assert ax_t.pos == Shape((0, 5, 7, Shape.broadcast))

    # Test transpose with both 'to' and 'ndim' options
    ax_t = ax.transpose(axes=(0, 1, 2), to=(0, 3, 2), ndim=4)
    assert all_close(ax_t.gather(), array.transpose((0, 2, 1)).reshape((12, 1, 35, 14)))
    assert ax_t.pos == Shape((0, Shape.broadcast, 7, 5))
    ax_t2 = ax.transpose(axes=(0, 1, 2), to=(0, 3, 2))
    assert all_close(ax_t2.gather(), ax_t.gather())


def test_broadcast_with_transpose(engine):
    array = np.random.uniform(size=(12, 15))
    pos = np.array((5, 7))
    ax = engine(array, pos=pos)

    # Broadcast along new axes
    ax_b = ax.transpose(axes=(0, 1), to=(2, 3), ndim=4)
    assert all_close(ax_b.gather(), np.expand_dims(array, (0, 1)))
    assert ax_b.pos == (0, 0, 5, 7)

    # Broadcast along existing and new axes
    ax_b = ax.transpose(axes=(0, 1, Shape.broadcast), to=(2, 3, 4), ndim=5)
    assert all_close(ax_b.gather(), np.expand_dims(array, (0, 1, 4)))
    assert ax_b.pos == (0, 0, 5, 7, 0)


def test_broadcast(engine):
    """
    broadcast x along dim 1, and y along dim 3
    broadcast z along both dims
    then test if these arrays can be added, multiplied, etc.
    """
    x = engine(np.random.uniform(size=100))
    y = x.transpose(0, 1, ndim=3)
    z = empty_like(x, shape=(100, 100), pos=(0, 0))
    add(x, y, out=z)


def test_sparse(engine):
    # construct a sparse array
    a1 = engine(((1, 2, 3), (4, 5, 6)), pos=(0, 5))
    a2 = engine(((1, 2),), pos=(3, 5))
    a3 = engine(6, shape=(1, 1), pos=(0, 0))
    aout = engine(5, shape=(1, 1), pos=(4, 8))
    sparse = SparseArray((a1, a2), shape=(4, 8))
    sg = sparse.gather()
    assert sg.shape == (4, 8)
    assert all_close(sg[0:2, 5:8], a1)
    assert all_close(sg[3, 5:7], a2[3, :])

    s3 = SparseArray((a3,), shape=(4, 8))
    add(sparse, s3, out=sparse)
    sg = sparse.gather()
    assert all_close(sg[0:2, 5:8], a1)
    assert all_close(sg[3, 5:7], a2)
    assert all_close(sg[0, 0], 6)

    with pytest.raises(IndexError):
        SparseArray((aout,), shape=(4, 8))
