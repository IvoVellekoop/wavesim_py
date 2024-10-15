from abc import abstractmethod

from wavesim.engine import scalar, Array


def scale(alpha: scalar, a: Array, *, offset: scalar = 0.0, out: Array):
    """Computes α·a + offset"""
    assert a.pos == out.pos
    assert a.shape == out.shape
    assert a.engine is out.engine

    out.engine.scale(alpha, a, offset=offset, out=out)


def matmul(matrix: Array, x: Array, axis: int, *, out: Array):
    """Matrix multiplication with specified matrix along specified axis
    Args:
        matrix: matrix (N × Μ) to multiply with
        x: input data
        axis: axis along which to multiply. The dimension of this axis must match the number of columns in the matrix (Μ)
        out: output array. The shape of this array must match the input array, except for the specified axis, which will have size N
    Returns:
        The result of the matrix multiplication, with the specified axis now having size N
    """
    assert matrix.engine == x.engine == out.engine
    assert matrix.shape[1] == x.shape[axis]
    assert out.shape == x.shape[:axis] + (matrix.shape[0],) + x.shape[axis + 1 :]

    out.engine.matmul(matrix, x, axis, out=out)


def mix(alpha: scalar, a: Array, beta: scalar, b: Array, *, out: Array):
    """Computes α·a + β·b
    This is the only function that can combine sparse and non-sparse data.
    """
    assert a.pos == b.pos == out.pos
    assert a.shape == b.shape == out.shape

    if a.is_multi:
        if b.is_multi:
            raise ValueError("Cannot mix two sparse arrays")
        return mix(beta, b, alpha, a, out=out)  # swap a and b

    if b.is_multi:
        if not (alpha == 1.0 and a is out):
            scale(alpha, a, out=out)  # α·a->out
        for subarray in b:
            o = out[subarray.slices]
            o.engine.mix(alpha, o, beta, subarray, out=o)
        return

    assert a.engine is b.engine is out.engine

    out.engine.mix(alpha, a, beta, b, out=out)


def inner_product(a: Array, b: Array) -> complex:
    """Computes the inner product of two arrays (squashed to vectors)

    The multi-dimensional arrays are flattened before computing the inner product..
    The inner product is linear in the second argument (b), and conjugate-linear in the first argument (a).
    When a is b, the result is guaranteed to be real.
    """
    assert a.pos == b.pos
    assert a.shape == b.shape
    assert a.engine is b.engine

    return a.engine.inner_product(a, b)


def add(a: Array, b: Array, *, out: Array):
    """Computes a + b"""
    # default implementation
    mix(1.0, a, 1.0, b, out=out)


def subtract(a: Array, b: Array, *, out: Array):
    """Computes a - b"""
    # default implementation
    mix(1.0, a, -1.0, b, out=out)


def convolve(x: Array, kernel: Array, *, out: Array):
    """Computes the convolution x * y through a fast convolution.

    out = F⁻¹(F(x) · F(y))
    """
    assert x.pos == kernel.pos == out.pos
    assert x.shape == kernel.shape == out.shape
    assert x.engine is kernel.engine is out.engine

    out.engine.convolve(x, kernel, out=out)


def deconvolve(x: Array, kernel: Array, *, out: Array):
    """Computes the deconvolution of x by y through a fast convolution

    out = F⁻¹(F(x) / F(y))
    """
    assert x.pos == kernel.pos == out.pos
    assert x.shape == kernel.shape == out.shape
    assert x.engine is kernel.engine is out.engine

    out.engine.deconvolve(x, kernel, out=out)


@abstractmethod
def enclosing_circle(self, x: Array) -> tuple[complex, float]:
    """Computes a circle enclosing all complex values in the array

    The circle does not need to be the smallest enclosing circle. It just should be large enough to contain all values:

    max |x-c| ≤ r

    Returns:
        (c:complex, r:float) the center and radius of the circle
    """
    return x.engine.enclosing_circle(x)


def multiply(a: Array, b: Array, out: Array):
    """Element-wise multiplication."""
    assert a.pos == b.pos == out.pos
    assert a.shape == b.shape == out.shape
    assert a.engine is b.engine is out.engine

    out.engine.multiply(a, b, out=out)
