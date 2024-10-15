"""Tests the basic operations (mix, add, convolve, etc.) for the various engines"""

import numpy as np
import pytest
from wavesim.multiengine import BlockArray, SparseArray
from wavesim.functions import scale, mix, add, subtract, convolve, deconvolve, multiply
from wavesim.numpyengine import NumpyArray
from . import random_vector, allclose

shape = (3, 4, 5)
x = random_vector(shape)
y = random_vector(shape)


@pytest.fixture(params=(NumpyArray,))
def engine(request):
    engine = request.param
    return engine


@pytest.fixture(params=("x", "y", "z"))
def xyz(engine, request):
    ax = engine(x)
    ay = engine(y)
    if request.param == "x":
        az = ax
    elif request.param == "y":
        az = ay
    else:
        az = engine(None, shape=x.shape)
    return ax, ay, az


def test_allocate(engine):
    """Tests allocating new arrays and gathering back the data"""

    # assign with array value
    ax = engine(x)
    assert ax.shape == x.shape
    assert ax.pos == (0, 0, 0)
    assert allclose(x, ax.gather())

    # assign with constant value
    ax = engine(1.0, shape=x.shape)
    assert ax.shape == x.shape
    assert ax.pos == (0, 0, 0)
    assert allclose(1.0, ax.gather())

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
    assert allclose(x, ax.gather())


def test_mutable():
    """Tests if the array is mutable"""
    ax = NumpyArray(x)
    ax[0] = -1
    assert allclose(ax.gather()[0], -1)


def test_add(xyz):
    """Tests adding two arrays"""
    ax, ay, az = xyz
    add(ax, ay, out=az)
    assert allclose(x + y, az.gather())


def test_subtract(xyz):
    """Tests subtracting two arrays"""
    ax, ay, az = xyz
    subtract(ax, ay, out=az)
    assert allclose(x - y, az.gather())


def test_multiply(xyz):
    """Tests pointwise multiplication of two arrays"""
    ax, ay, az = xyz
    multiply(ax, ay, out=az)
    assert allclose(x * y, az.gather())


@pytest.mark.parametrize("alpha", [1.0, 0.0, 0.5, -1.0])
@pytest.mark.parametrize("beta", [1.0, 0.0, 0.5, -1.0])
def test_mix(xyz, alpha, beta):
    """Tests mixing two arrays"""
    ax, ay, az = xyz
    mix(alpha, ax, beta, ay, out=az)
    assert allclose(alpha * x + beta * y, az.gather())


def test_scale(xyz, engine):
    """Tests scaling an array"""
    ax, _, az = xyz
    scale(2.0, ax, offset=3.0, out=az)
    assert allclose(2.0 * x + 3.0, az.gather())


def test_convolve(xyz):
    """Tests convolving two arrays"""
    ax, ay, az = xyz
    if az is ay:
        with pytest.raises(ValueError):
            convolve(ax, ay, out=az)
    else:
        convolve(ax, ay, out=az)
        correct = np.fft.ifftn(np.fft.fftn(x) * y)
        assert allclose(correct, az.gather())


def test_deconvolve(xyz):
    """Tests convolving two arrays"""
    ax, ay, az = xyz
    if az is ay:
        with pytest.raises(ValueError):
            deconvolve(ax, ay, out=az)
    else:
        deconvolve(ax, ay, out=az)
        correct = np.fft.ifftn(np.fft.fftn(x) / y)
        assert allclose(correct, az.gather())


def test_slicing(engine):
    ax = engine(x)
    # basic slicing
    assert allclose(x, ax.gather())
    assert allclose(x[1:], ax[1:].gather())
    assert allclose(x[1:, 2:], ax[1:, 2:].gather())
    assert allclose(x[1:, 2:, 3:], ax[1:, 2:, 3:].gather())
    assert allclose(x[1:, 2:, 3:4], ax[1:, 2:, 3:4].gather())
    assert allclose(x[:, :2], ax[:, :2].gather())
    assert allclose(x[1:, 2:, ::2], ax[1:, 2:, ::2].gather())
    assert allclose(x[1:2, 2:3, 3:4:5], ax[1:2, 2:3, 3:4:5].gather())
    assert allclose(x[1:2:3, 2:3:4, 3:4:5], ax[1:2:3, 2:3:4, 3:4:5].gather())

    # test if slices are writable
    ax[1:, 1:2] = -2
    assert allclose(ax[1:, 1:2].gather(), -2)


def test_sparse(engine):
    # construct a sparse array
    a1 = engine(((1, 2, 3), (4, 5, 6)), pos=(0, 5))
    a2 = engine(((1, 2),), pos=(3, 5))
    a3 = engine(6, shape=(1, 1), pos=(0, 0))
    aout = engine(5, shape=(1, 1), pos=(4, 8))
    sparse = SparseArray((a1, a2), shape=(4, 8))
    sg = sparse.gather()
    assert sg.shape == (4, 8)
    assert allclose(sg[0:2, 5:8], a1.gather())
    assert allclose(sg[3, 5:7], a2.gather())

    s3 = SparseArray((a3,), shape=(4, 8))
    add(sparse, s3, out=sparse)
    sg = sparse.gather()
    assert allclose(sg[0:2, 5:8], a1.gather())
    assert allclose(sg[3, 5:7], a2.gather())
    assert allclose(sg[0, 0], 6)

    with pytest.raises(IndexError):
        SparseArray((aout), shape=(4, 8))
