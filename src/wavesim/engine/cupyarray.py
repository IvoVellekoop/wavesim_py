import cupy as cp
import cupyx.scipy.fft as cufft
from cupy import cuda
from typing import Any, Generator, Sequence, overload
import numpy as np
from numpy.typing import NDArray

from wavesim.engine.array import Backend, scalar, Array, array_index, array_slices
from wavesim.engine.numpyarray import NumpyArray
from wavesim.engine.index_utils import shape_like
import wavesim.engine.blockarray as blockarray
import logging

logger = logging.getLogger(__name__)


class CupyBackend(Backend):
    """The cupy backend for allocating new arrays"""

    def __init__(self, dtype):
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

    def copy_from(self, source):
        # todo: think what should be part of copy_from, allocate, or constructor
        if isinstance(source, CupyArray):
            cp.copyto(self.d, source.d)
        elif np.isscalar(source):
            self.d.fill(source)
        elif isinstance(source, cp.ndarray):
            cp.copyto(self.d, source)  # todo: not tested.
        elif isinstance(source, NumpyArray):
            return self.copy_from(source.d)
        elif isinstance(source, np.ndarray):
            logger.warning(
                "Allocating temporary array on GPU to copy from array. This may cause a significant slowdown."
            )
            cp.copyto(self.d, cp.asarray(source, dtype=self.d.dtype))
        else:
            raise ValueError(f"Cannot copy from source of type {type(source)}")

    def inner_product(self, other: "CupyArray", /) -> complex:
        retval = cp.vdot(self.d, _get_value(other, self.d.dtype))  # type: ignore
        return retval.real if self is other else retval  # remove small imaginary part if present

    def divide(self, b: "CupyArray | scalar", /, *, out: "CupyArray"):
        for out_, a_, b_ in blocked(out.dtype, out, self, b):  # todo: not tested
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
        out.d = cufft.fftn(self.d, axes=axes, overwrite_x=(self is out))

    def ifft(self, /, *, axes: tuple[int, ...], out: "CupyArray"):
        """Perform an inverse FFT along the specified axes"""
        if not isinstance(out, CupyArray):
            raise TypeError("Output must be a CupyArray")
        out.d = cufft.ifftn(self.d, axes=axes, overwrite_x=(self is out))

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

    def enclosing_circle(self, enforce_gain_free=False) -> tuple[complex, float]:
        # we could convert this to a kernel to avoid
        # memory allocation in the last step.
        # however, since this is only done once, before
        # other data is allocated,
        # it is probably not worth the effort.
        r_min = self.d.real.min()
        r_max = self.d.real.max()
        i_min = self.d.imag.min()
        i_max = self.d.imag.max()
        if enforce_gain_free and i_min < 0:
            raise ValueError("Imaginary part of the array musts be non-negative.")

        c = (r_min + r_max) / 2 + 1j * (i_min + i_max) / 2
        r = abs(self.d - c).max()
        return complex(c), float(r)


# Kernels for the cupy engine.
_cupy_mix = cp.ElementwiseKernel(
    "A alpha, B a, C beta, D b",
    "E out",
    "out = alpha * a + beta * b",
    "mix",
    no_return=True,
)

_cupy_lerp = cp.ElementwiseKernel(
    "T a, T b, T weight",
    "T out",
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
