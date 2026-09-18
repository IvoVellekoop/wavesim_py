from types import NotImplementedType

import cupy as cp
import cupyx.scipy.fft as cufft
from cupy import cuda
from typing import Any, Generator, Sequence, overload
import numpy as np
from numpy.typing import NDArray

from wavesim.engine.array import Backend, scalar, Array
from wavesim.engine.numpyarray import NumpyArray
from wavesim.engine.index_utils import shape_like, array_index, array_slices
import wavesim.engine.blockarray as blockarray
import logging

logger = logging.getLogger(__name__)


class CupyBackend(Backend):
    """The cupy backend for allocating new arrays"""

    def __init__(self, dtype=np.float32):
        super().__init__(dtype)

    def allocate(
        self,
        data: np.ndarray | scalar | cp.ndarray | Array | None,
        shape: shape_like | None = None,
        is_complex: bool | None = None,
        copy: bool = True,
    ) -> Array:
        if isinstance(data, CupyArray):
            data = data.d
        elif isinstance(data, Array):
            data = data.gather()
        if is_complex is None:
            is_complex = False if data is None else bool(cp.iscomplexobj(data))
        return CupyArray(data, shape=shape, dtype=self.cdtype if is_complex else self.dtype, copy=copy)


class CupyArray(Array):
    """Cupy-implementation of the array interface.

    This implementation is not shared, it is only used internally by the cupy engine.
    """

    d: cp.ndarray

    def __init__(
        self,
        data: cp.ndarray | Array | scalar | None,
        *,
        device: cuda.Device | int | None = None,
        shape: shape_like | None = None,
        copy: bool = False,
        dtype=None,
    ):
        """Constructs a new CupyArray.
        Args:
            data: data to fill the array with (scalar, numpy array, or Array)
            device: cuda device (from cupy) or integer enumeration of the device to place the array on.
                If None, the currently active device is used.
            shape: shape of the array, only used when data is a scalar, ignored otherwise.
            copy:
                If False (default) and the data is a ndarray of the correct type, the data array is stored directly.
                if True, the data is copied into the new array. This value is ignored for scalars.
        """
        if isinstance(data, CupyArray):
            data = data.d  # todo: not tested. remove?
        with cp.cuda.Device(device) as device:
            if data is None:
                if shape is None or dtype is None:
                    raise ValueError("Shape and dtype must be specified when data is None")
                self.d = cp.empty(shape, dtype=dtype)
            elif np.isscalar(data):
                if shape is None:
                    raise ValueError("Shape must be specified when data is a scalar")
                self.d = cp.full(shape, data, dtype=dtype)
            elif isinstance(data, cp.ndarray):
                # todo: not tested (copying CupyArray, across devices or on same device)
                self.d = data.copy() if (copy or data.device != device) else data  # type: ignore
            elif isinstance(data, Array):
                data = data.gather()  # todo: not tested. (remove?)
                self.d = cp.array(data, dtype=dtype) if copy else cp.asarray(data, dtype=dtype)
            else:
                self.d = cp.array(data, dtype=dtype) if copy else cp.asarray(data, dtype=dtype)

        if shape is not None and self.d.shape != tuple(shape):
            raise ValueError(f"Shape of data {self.d.shape} does not match specified shape {shape}")

        super().__init__(shape=self.d.shape, dtype=self.d.dtype)

    @overload
    def __getitem__(self, key: array_index) -> scalar: ...

    @overload
    def __getitem__(self, key: array_slices) -> "Array": ...

    def __getitem__(self, key: array_slices) -> "Array | scalar":
        """Return a view of the array with the specified slices.

        Args:
            numpy-style indexing expression, which can be a single integer or slice, a tuple of integer/slice objects

        Raises:
            IndexError: if the slice is out of bounds
        """
        data = self.d[key]
        if data.ndim == 0:
            return data.item()  # cupy returns a scalar array
        else:
            return CupyArray(self.d[key])

    def gather(self) -> NDArray[np.number]:
        return self.d.get()

    def _copy_from(self, source: Array | scalar | np.ndarray | cp.ndarray) -> NotImplementedType | None:
        # todo: think what should be part of copy_from, allocate, or constructor
        if isinstance(source, CupyArray) or isinstance(source, NumpyArray):
            source = source.d

        if np.isscalar(source):
            self.d.fill(source)
        elif isinstance(source, cp.ndarray):
            cp.copyto(self.d, source)  # todo: not tested.
        elif isinstance(source, np.ndarray):
            logger.warning(
                "Allocating temporary array on GPU to copy from numpy array. "
                "This may cause a significant slowdown. If possible, construct the CupyArray directly from the numpy array instead of copying."
            )
            cp.copyto(self.d, cp.asarray(source, dtype=self.d.dtype))
        else:
            return NotImplemented

    def inner_product(self, other: "CupyArray", /) -> complex:
        retval = cp.vdot(self.d, _get_value(other, self.d.dtype))  # type: ignore
        return retval.real if self is other else retval  # remove small imaginary part if present

    def norm_squared(self, /) -> float:
        """Computes the squared L2 norm of the array."""
        if self.is_complex:
            return float(_cupy_norm_kernel_complex(self.d).real)
        else:
            return inner_product(self, self)  # type: ignore

    def divide(self, b: "CupyArray | scalar", /, *, out: "CupyArray"):
        for out_, a_, b_ in blocked(out.dtype, out, self, b):
            cp.divide(a_, b_, out=out_)

    def add(self, b: "CupyArray | scalar", /, *, out: "CupyArray"):
        for out_, a_, b_ in blocked(out.dtype, out, self, b):
            cp.add(a_, b_, out=out_)

    def subtract(self, b: "CupyArray | scalar", /, *, out: "CupyArray"):
        for out_, a_, b_ in blocked(out.dtype, out, self, b):
            cp.subtract(a_, b_, out=out_)

    def mix(
        self, alpha: "CupyArray | scalar", beta: "CupyArray | scalar", b: "CupyArray | scalar", /, *, out: "CupyArray"
    ):
        """Computes out->α·a + β·b."""
        for out_, a_, alpha_, beta_, b_ in blocked(out.dtype, out, self, alpha, beta, b):
            _cupy_mix(alpha_, a_, beta_, b_, out_)

    def lerp(self, b: "CupyArray | scalar", weight: "CupyArray | scalar", /, *, out: "CupyArray"):
        """Computes out->a + weight·(b-a)."""
        for out_, a_, b_, weight_ in blocked(out.dtype, out, self, b, weight):
            _cupy_lerp(a_, b_, weight_, out_)

    def multiply(self, b: "CupyArray | scalar", /, *, out: "CupyArray"):
        for out_, a_, b_ in blocked(out.dtype, out, self, b):
            cp.multiply(a_, b_, out=out_)

    def matmul(self, matrix: "CupyArray", /, *, axis: int, out: "CupyArray"):
        """Matrix multiplication along one axis.

        The multiplication is performed along the specified axis, all other axes of the input are untouched.
        All 1-D slices along the specified axis, are left-multiplied by ``matrix``, and stored in the corresponding
        slice of the output array. Requires ``input.shape(axis) == matrix.shape(1)`` and ``output.shape(axis) == matrix.shape(0)``
        """
        # create a view of both input and output, where the axis over which we multiply are
        # moved to second last axis

        d_in = cp.moveaxis(self.d, axis, self.d.ndim - 2)
        d_out = cp.moveaxis(out.d, axis, self.d.ndim - 2)
        cp.matmul(matrix.d, d_in, out=d_out)

    def fft(self, /, *, axes: tuple[int, ...], out: "CupyArray"):
        """Perform an FFT along the specified axes"""
        if not isinstance(out, CupyArray):
            raise TypeError("Output must be a CupyArray")
        if out.d.shape != self.d.shape:
            raise ValueError(f"Output shape {out.d.shape} does not match input shape {self.d.shape}")
        out.d = cufft.fftn(self.d, axes=axes, overwrite_x=(self is out))

    def ifft(self, norm: str = None, /, *, axes: tuple[int, ...], out: "CupyArray"):
        """Perform an inverse FFT along the specified axes"""
        if not isinstance(out, CupyArray):
            raise TypeError("Output must be a CupyArray")
        if out.d.shape != self.d.shape:
            raise ValueError(f"Output shape {out.d.shape} does not match input shape {self.d.shape}")
        out.d = cufft.ifftn(self.d, axes=axes, norm=norm, overwrite_x=(self is out))

    @property
    def is_full(self):
        return True

    def roll_axis(self, count: int = -1, ndim: int | None = None) -> "CupyArray":
        d = self.d
        if ndim is not None:
            # add new axes at the start of the array until we have enough dimensions
            d = cp.expand_dims(d, tuple(range(ndim - d.ndim)))
        for _ in range(count % d.ndim):
            d = cp.moveaxis(d, -1, 0)  # take last axis and prepend to the beginning
        return CupyArray(d)

    def transpose(self, axes: Sequence[int]) -> Array:
        return CupyArray(self.d.transpose(axes))


# Kernels for the cupy engine.
_cupy_mix = cp.ElementwiseKernel(
    "A alpha, B a, C beta, D b",
    "E out",
    "out = alpha * a + beta * b",
    "mix",
    no_return=True,
)

_cupy_lerp = cp.ElementwiseKernel(
    "A a, B b, C weight",
    "D out",
    "out = a + weight * (b - a)",
    "lerp",
    no_return=True,
)


def _get_value(x: "CupyArray | scalar", dtype):
    if isinstance(x, CupyArray):
        return x.d
    elif np.isscalar(x):
        return cp.asarray(x, dtype=dtype)
    else:
        raise ValueError(f"Expected a CupyArray or scalar, got {type(x)}")


def blocked(
    dtype,
    *args: Array | scalar,
) -> Generator[tuple[cp.ndarray, *tuple[scalar | cp.ndarray, ...]], Any, Any]:
    """Helper to allow writing to a BlockArray output and to allow mixing scalar and Array inputs"""
    out = args[0]
    if isinstance(out, CupyArray):
        yield tuple((_get_value(a, dtype) for a in args))  # type: ignore
    elif isinstance(out, blockarray.BlockArray):
        all_blocks = list(blockarray.blocked(out, *args[1:]))
        for blocks in all_blocks:
            yield tuple(_get_value(b, dtype) for b in blocks)  # type: ignore
    else:
        raise ValueError("Output array must be a CupyArray")


_cupy_norm_kernel_complex = cp.ReductionKernel(
    "T x",  # input params
    "T z",  # output params
    "x.real() * x.real() + x.imag() * x.imag()",  # map
    "a + b",  # reduce
    "z = a",  # post-reduction map
    "0",  # identity value
    "l2norm",  # kernel name
)

if __name__ == "__main__":
    from cupyx.profiler import benchmark
    from cupy.cuda import memory_hooks

    c_ = cp.ones((3, 1000, 100, 100), dtype=np.complex64)
    from timeit import timeit

    _cupy_norm_kernel_complex(c_)
    _cupy_norm_kernel_complex(c_[0])
    cp.vdot(c_, c_)
    cp.linalg.norm(c_.ravel())
    c0 = c_[0]

    print(benchmark(lambda: _cupy_norm_kernel_complex(c_), n_repeat=1000))
    print(benchmark(lambda: _cupy_norm_kernel_complex(c_[0]), n_repeat=1000))
    print(benchmark(lambda: _cupy_norm_kernel_complex(c0), n_repeat=1000))
    print(benchmark(lambda: cp.vdot(c_, c_), n_repeat=1000))
    print(benchmark(lambda: cp.linalg.norm(c_.ravel()), n_repeat=1000))

    hook = memory_hooks.LineProfileHook()
    with hook:
        _cupy_norm_kernel_complex(c_)
    print("cupy norm kernel complex")
    hook.print_report()
    with hook:
        cp.vdot(c_, c_)
    print("cupy vdot")
    hook.print_report()
    with hook:
        cp.linalg.norm(c_.ravel())
    print("cupy linalg norm")
    hook.print_report()
