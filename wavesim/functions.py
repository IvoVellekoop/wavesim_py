from wavesim.engine import scalar, Array


def scale(alpha: scalar, a: Array, *, offset: scalar = 0.0, out: Array):
    """Computes α·a + offset"""
    assert a.pos == out.pos
    assert a.shape == out.shape

    out.scale(alpha, a, offset=offset)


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
    assert matrix.shape[1] == x.shape[axis]
    assert out.shape == x.shape[:axis] + (matrix.shape[0],) + x.shape[axis + 1 :]

    out.matmul(matrix, x, axis)


def mix(alpha: scalar, a: Array, beta: scalar, b: Array, *, out: Array):
    """Computes α·a + β·b
    This is the only function that can combine sparse and non-sparse data.
    """
    assert a.pos == b.pos == out.pos
    assert a.shape == b.shape == out.shape

    out.mix(alpha, a, beta, b)


def inner_product(a: Array, b: Array) -> complex:
    """Computes the inner product of two arrays (squashed to vectors)

    The multi-dimensional arrays are flattened before computing the inner product..
    The inner product is linear in the second argument (b), and conjugate-linear in the first argument (a).
    When a is b, the result is guaranteed to be real.
    """
    assert a.pos == b.pos
    assert a.shape == b.shape

    return a.inner_product(b)


def add(a: Array, b: Array, *, out: Array):
    """Computes a + b"""
    # default implementation
    out.add(a, b)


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

    if kernel is out:
        raise ValueError("The output array must be different from the kernel")
    if x is not out:
        out.set(x)
    out.fft()
    out.multiply(out, kernel)
    out.ifft()


def deconvolve(x: Array, kernel: Array, *, out: Array):
    if kernel is out:
        raise ValueError("The output array must be different from the kernel")
    if x is not out:
        out.set(x)
    out.fft()
    out.divide(out, kernel)
    out.ifft()


def multiply(a: Array, b: Array, out: Array):
    """Element-wise multiplication."""
    assert a.pos == b.pos == out.pos
    assert a.shape == b.shape == out.shape

    out.multiply(a, b)


def divide(a: Array, b: Array, out: Array):
    """Element-wise multiplication."""
    assert a.pos == b.pos == out.pos
    assert a.shape == b.shape == out.shape

    out.divide(a, b)
