"""Tests the basic operations (mix, add, convolve, etc.) for the various engines"""

import numpy as np
import pytest
from wavesim.multiarray import MultiArray
from wavesim.functions import scale, mix, add, subtract, convolve, deconvolve, multiply
from wavesim.numpyengine import NumpyEngine
from . import random_vector, allclose

shape = (3, 4, 5)
x = random_vector(shape)
y = random_vector(shape)


@pytest.fixture(params=(NumpyEngine,))
def engine(request):
    engine = request.param()
    return engine


@pytest.fixture(params=("x", "y", "z"))
def xyz(engine, request):
    ax = engine.allocate(x)
    ay = engine.allocate(y)
    if request.param == "x":
        az = ax
    elif request.param == "y":
        az = ay
    else:
        az = engine.allocate(None, shape=x.shape)
    return ax, ay, az


def test_allocate(engine):
    """Tests allocating new arrays and gathering back the data"""

    # assign with array value
    ax = engine.allocate(x)
    assert ax.shape == x.shape
    assert ax.pos == (0, 0, 0)
    assert allclose(x, ax.gather())

    # assign with constant value
    ax = engine.allocate(1.0, shape=x.shape)
    assert ax.shape == x.shape
    assert ax.pos == (0, 0, 0)
    assert allclose(1.0, ax.gather())

    # allocate non-initialized
    ax = engine.allocate(None, shape=x.shape)
    assert ax.shape == x.shape
    assert ax.pos == (0, 0, 0)

    # allocate with position
    ax = engine.allocate(x, shape=x.shape, pos=(1, 2, 3))
    assert ax.shape == x.shape
    assert ax.pos == (1, 2, 3)
    assert allclose(x, ax.gather())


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
    ax = engine.allocate(x)
    assert allclose(x, ax.gather())
    assert allclose(x[1:], ax[1:].gather())
    assert allclose(x[1:, 2:], ax[1:, 2:].gather())
    assert allclose(x[1:, 2:, 3:], ax[1:, 2:, 3:].gather())
    assert allclose(x[1:, 2:, 3:4], ax[1:, 2:, 3:4].gather())
    assert allclose(x[:, :2], ax[:, :2].gather())
    assert allclose(x[1:, 2:, ::2], ax[1:, 2:, ::2].gather())
    assert allclose(x[1:2, 2:3, 3:4:5], ax[1:2, 2:3, 3:4:5].gather())
    assert allclose(x[1:2:3, 2:3:4, 3:4:5], ax[1:2:3, 2:3:4, 3:4:5].gather())


def test_sparse(engine):
    # construct a sparse array
    a1 = engine.allocate(np.zeros((3, 4, 5)))
    sparse = MultiArray()
