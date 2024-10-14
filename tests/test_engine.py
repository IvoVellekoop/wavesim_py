"""Tests the basic operations (mix, add, convolve, etc.) for the various engines"""

import pytest
from wavesim.engine import mix, add, subtract, multiply, convolve, deconvolve
from wavesim.numpyengine import NumpyEngine
from . import random_vector, allclose

shape = (3, 4, 5)
x = random_vector(shape)
y = random_vector(shape)


@pytest.fixture(params=(NumpyEngine,))
def engine(request):
    engine = request.param()
    return engine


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


@pytest.mark.parametrize("out", ["x", "y", "z"])
def test_add(engine, out):
    """Tests adding two arrays"""
    ax = engine.allocate(x)
    ay = engine.allocate(y)
    if out == "x":
        az = ax
    elif out == "y":
        az = ay
    else:
        az = engine.allocate(None, shape=x.shape)
    add(ax, ay, out=az)
    assert allclose(x + y, az.gather())


@pytest.mark.parametrize("out", ["x", "y", "z"])
def test_subtract(engine, out):
    """Tests subtracting two arrays"""
    ax = engine.allocate(x)
    ay = engine.allocate(y)
    if out == "x":
        az = ax
    elif out == "y":
        az = ay
    else:
        az = engine.allocate(None, shape=x.shape)
    subtract(ax, ay, out=az)
    assert allclose(x - y, az.gather())


@pytest.mark.parametrize("out", ["x", "y", "z"])
def test_multiply(engine, out):
    """Tests pointwise multiplication of two arrays"""
    ax = engine.allocate(x)
    ay = engine.allocate(y)
    if out == "x":
        az = ax
    elif out == "y":
        az = ay
    else:
        az = engine.allocate(None, shape=x.shape)
    multiply(ax, ay, out=az)
    assert allclose(x * y, az.gather())


@pytest.mark.parametrize("alpha", [1.0, 0.0, 0.5, -1.0])
@pytest.mark.parametrize("beta", [1.0, 0.0, 0.5, -1.0])
@pytest.mark.parametrize("out", ["x", "y", "z"])
def test_mix(engine, alpha, beta, out):
    """Tests mixing two arrays"""
    ax = engine.allocate(x)
    ay = engine.allocate(y)
    if out == "x":
        az = ax
    elif out == "y":
        az = ay
    else:
        az = engine.allocate(None, shape=x.shape)
    mix(alpha, ax, beta, ay, out=az)
    assert allclose(alpha * x + beta * y, az.gather())
