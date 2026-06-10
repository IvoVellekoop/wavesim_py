import cupy as cp
import cupyx.scipy.fft as cufft
from cupy import cuda
from typing import Sequence
import numpy as np
from numpy.typing import NDArray

from wavesim.engine.array import Backend, scalar, Array
from wavesim.engine.numpyarray import NumpyArray
from wavesim.engine.index_utils import shape_like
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
            data: numpy array to copy into the new array
            device: cuda device (from cupy) or integer enumeration of the device to place the array on.
                If None, the currently active device is used.
            shape: shape of the array, only used when data is a scalar, ignored otherwise.
            copy:
                If False (default) and the data is a ndarray of the correct type, the data array is stored directly.
                if True, the data is copied into the new array. This value is ignored for scalars.
        """
        if isinstance(data, CupyArray):
            data = data.d
        with cp.cuda.Device(device) as device:
            if data is None:
                if shape is None:
                    raise ValueError("Shape must be specified when data is a scalar")
                if dtype is None:
                    raise ValueError("dtype must be specified when data is None")
                self.d = cp.empty(shape, dtype=dtype)
            elif np.isscalar(data):
                if shape is None:
                    raise ValueError("Shape must be specified when data is a scalar")
                self.d = cp.full(shape, data, dtype=dtype)
            elif isinstance(data, cp.ndarray):
                if data.device == device:  # type: ignore # type checker fails to recognize that data is a cupy array here
                    self.d = data.copy() if copy else data  # type: ignore
                else:
                    self.d = cp.empty_like(data)
                    cp.copyto(self.d, data)
            elif isinstance(data, Array):
                data = data.gather()
                self.d = cp.array(data, dtype=dtype) if copy else cp.asarray(data, dtype=dtype)
            else:
                self.d = cp.array(data, dtype=dtype) if copy else cp.asarray(data, dtype=dtype)

        super().__init__(shape=self.d.shape, dtype=self.d.dtype)

    def __getitem__(self, slices):  # don't type hint (already done in array.py)
        """Return a view of the array with the specified slices.

        Args:
            numpy-style indexing expression, which can be a single integer or slice, a tuple of integer/slice objects

        Raises:
            IndexError: if the slice is out of bounds
        """
        data = self.d[slices]
        if cp.isscalar(data):
            return data
        else:
            return CupyArray(self.d[slices])

    def gather(self) -> NDArray[np.number]:
        return self.d.get()

    def copy_from(self, source):
        if isinstance(source, CupyArray):
            cp.copyto(self.d, source.d)
        elif np.isscalar(source):
            self.d.fill(source)
        elif isinstance(source, cp.ndarray):
            cp.copyto(self.d, source)
        elif isinstance(source, NumpyArray):
            return self.copy_from(source.d)
        elif isinstance(source, np.ndarray):
            logger.warning(
                "Allocating temporary array on GPU to copy from numpy array. This may cause a significant slowdown."
            )
            cp.copyto(self.d, cp.asarray(source, dtype=self.d.dtype))
        else:
            raise ValueError(f"Cannot copy from source of type {type(source)}")

    def inner_product(self, other: "CupyArray", /) -> complex:
        retval = cp.vdot(self.d, other.d)
        return retval.real if self is other else retval  # remove small imaginary part if present

    def divide(self, b: "CupyArray | scalar", /, *, out: "CupyArray"):
        cp.divide(self.d, _get_value(b, out.dtype), out=out.d)

    def add(self, b: "CupyArray | scalar", /, *, out: "CupyArray"):
        cp.add(self.d, _get_value(b, out.dtype), out=out.d)

    def subtract(self, b: "CupyArray | scalar", /, *, out: "CupyArray"):
        cp.subtract(self.d, _get_value(b, out.dtype), out=out.d)

    def mix(
        self, alpha: "CupyArray | scalar", beta: "CupyArray | scalar", b: "CupyArray | scalar", /, *, out: "CupyArray"
    ):
        """Computes out->α·a + β·b."""
        _cupy_mix(_get_value(alpha, out.dtype), self.d, _get_value(beta, out.dtype), _get_value(b, out.dtype), out.d)

    def lerp(self, b: "CupyArray | scalar", weight: "CupyArray | scalar", /, *, out: "CupyArray"):
        """Computes out->a + weight·(b-a)."""
        _cupy_lerp(self.d, _get_value(b, out.dtype), _get_value(weight, out.dtype), out.d)

    def multiply(self, b: "CupyArray | scalar", /, *, out: "CupyArray"):
        cp.multiply(self.d, _get_value(b, out.dtype), out=out.d)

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
        out.d = cufft.fftn(self.d, axes=axes, overwrite_x=(self is out))

    def ifft(self, /, *, axes: tuple[int, ...], out: "CupyArray"):
        """Perform an inverse FFT along the specified axes"""
        out.d = cufft.ifftn(self.d, axes=axes, overwrite_x=(self is out))

    @property
    def is_full(self):
        return True

    def roll_axis(self, count: int = -1):
        d = self.d
        for _ in range(count % self.ndim):
            d = cp.moveaxis(d, -1, 0)  # take last axis and prepend to the beginning
        return CupyArray(d)

    def transpose(
        self, axes: int | Sequence[int | None], *, to: int | Sequence[int] | None = None, ndim: int | None = None
    ) -> Array:

        from_axes, new_axes, shape = self._parse_transpose(axes, to, ndim)
        d = cp.expand_dims(self.d.transpose(from_axes), new_axes)
        return CupyArray(d, shape=shape)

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


# @dispatch
# def ifft_normalization(x: CupyArray, norm: str, /, *, axes: tuple[int, ...], out: CupyArray):
#     """Perform an inverse FFT along the specified axis"""
#     if out.shape != x.shape or out.dtype != x.dtype or (out.dtype != np.complex64 and out.dtype != np.complex128):
#         raise ValueError("Output array must have the same shape and dtype as the input array")
#     out.d = cufft.ifftn(x.d, axes=axes, norm=norm, overwrite_x=(x is out))


def _get_value(x: CupyArray | scalar, dtype) -> np.ndarray | scalar:
    if isinstance(x, CupyArray):
        if x.dtype != dtype:
            # allow upcasting from real to complex, needs to have same precision (float32 to complex64, float64 to complex128)
            if not (x.dtype, dtype) in [(np.float32, np.complex64), (np.float64, np.complex128)]:
                raise ValueError(f"Array dtype {x.dtype} does not match expected dtype {dtype}")
        return x.d
    else:
        # converts scalar and float to cupy scalars, and checks that the dtype is compatible with the output array
        return cp.asarray(x, dtype=dtype)
