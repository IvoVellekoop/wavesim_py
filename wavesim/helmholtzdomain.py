import numpy as np
import numba
import cupy

from wavesim.domain import Domain
from wavesim.engine import (
    dispatch,
    NumpyArray,
    Array,
    CupyArray,
    scale,
    block_shape,
    block_enumerate,
    ConstantArray,
    BlockArray,
    as_complex,
    block_map,
)
from wavesim.utilities import laplace_kernel_1d
from wavesim.wrapcorrecteddomain import DomainControllerV


# array has methods:
# get: return data as np array
# set: set data from np array or scalar
# mix: replace data by α·self + β·y. Has option for specifying an offset index for array y (which can be smaller than x)
# convolve: fast convolution with specified kernel
# edges: return 6-tuple with edge slices of specified width
# matmul: matrix multiplication with specified matrix along specified axis


class Helmholtz(Domain):
    """
    Helmholtz equation with an inhomogeneous refractive index.
    """

    def __init__(
        self,
        *,
        permittivity: Array,
        pixel_size: float,
        wavelength: float,
        periodic: tuple[bool, bool, bool] = (False, False, False),
        boundary_width: int = 8,
    ):
        super().__init__(
            shape=permittivity.shape,
            pixel_size=pixel_size,
            wavelength=wavelength,
            allocator=permittivity.factory().to_complex(),
            periodic=periodic,
        )
        self.shift, v_scat_norm = _center(permittivity)
        self.domains = np.array(block_shape(permittivity), dtype=object)
        block_periodic = np.logical_and(np.asarray(self.periodic), np.asarray(self.domains) == 1)
        for idx, block in block_enumerate(permittivity):
            self.domains[idx] = SubDomainV(
                block, pixel_size, self.shift[idx], v_scat_norm, block_periodic, boundary_width
            )

        self.domain_controller = DomainControllerV(self.domains)


class SubDomainV(Domain):
    def __init__(
        self, permittivity: Array, pixel_size: float, shift: Array, v_scat_norm: float, periodic, boundary_width: int
    ):
        # DomainControllerV
        permittivity = as_complex(permittivity)
        factory = permittivity.factory()
        ndim = permittivity.ndim
        shape = permittivity.shape

        # parameter validation
        if boundary_width < 0:
            raise ValueError("boundary_width must be non-negative")
        for d in range(ndim):
            if shape[d] <= 2 * boundary_width:
                raise ValueError(f"Domain shape {shape} is too small for the given boundary width {boundary_width}")

        # construct the Laplace kernel for each axis
        self.kernels = [
            factory(_laplace_kernel(shape[d], periodic[d], pixel_size)).transpose(0, to=d, ndim=ndim) for d in ndim
        ]

        # compute the wrapping correction matrix V_wrap and adjust scale
        V_wrap = ...

        # scale and shift the kernels and V
        self.scale = -0.95j / (v_scat_norm + v_wrap_norm)  # scale factor to reduce ||V|| to 0.95
        self.shift = shift  # shift to reduce ||V||, stored as a BlockArray
        scale(self.scale, self.shift, offset=1.0, out=self.shift)  # shift = scale * shift + 1
        scale(self.k02, permittivity, out=permittivity)  # permittivity = k0² * permittivity
        scale(
            -self.scale, permittivity, offset=self.shift, out=permittivity
        )  # 1-V_scat todo: more effectie to scale permittivity once and include k02
        self.B_scat = permittivity
        for d, k in enumerate(self.kernels):
            scale(self.scale, k, offset=self.shift.value() if d == 0 else 0.0, out=k)

        # scale V_wrap and pre-compute the transpose
        self.v_wrap = np.empty((ndim, 2), dtype=object)
        self.v_wrap[:, 0] = factory(self.scale * v_wrap)
        self.v_wrap[:, 1] = self.v_wrap[0, 0].transpose((1, 0))

        # allocate wrap buffers

        # compute and store B = 1 - V
        # per domain data:
        #   - kernels
        #   - V_wrap
        #   - B_scat = 1 - V_scat

        # DomainControllerG
        # Preparation: for each domain:
        # given ||V_raw|| and shift
        # construct the Laplace kernel for each axis
        # compute wrapping correction matrices U (apply scaling when doing so)
        #
        # scale kernels and V by the scale factor
        # compute and store B = 1 - V

        # Note that the permittivity needs to be scaled with k0² to get the potential

        # Notify the domain controller about the shift and scale so that it can compute the kernels correctly


def _laplace_kernel(length: int, periodic: bool, pixel_size: float) -> np.ndarray:
    """This function is called by the DomainControllerV to compute the Fourier-space Laplace kernel for each block.

    It is called twice, first with scale = 1.0 to compute the kernel for computing the norm of V_wrap,
    and then with the actual scale that is used for the Helmholtz equation.
    """
    if periodic:
        kernel_1d = -np.fft.fftfreq(length, d=pixel_size) ** 2
    else:
        kernel_1d = laplace_kernel_1d(pixel_size, length)
        kernel_1d = np.fft.fft(kernel_1d).real
    return kernel_1d

    #
    # # Construct the propagator kernels
    # # Due to the way we construct it, there may be a small offset at k=0
    # # which we need to remove.
    # # This same offset needs to be removed from V_wrap, so that the wrapping correction is correct.
    # self.kernels = np.empty((*n_subdomains, self.ndim), dtype=object)
    # for template, shift, v_wrap_, kernels_ in block_iter(permittivity, self.shift, self.v_wrap, self.kernels):
    #     for d in range(self.ndim):
    #         kernel_1d = self.scale * kernel_1d
    #         if d == 0:
    #             kernel_1d = kernel_1d + shift.value
    #         kernels_[d] = new_like(template, kernel_1d).transpose(0, to=d, ndim=self.ndim)
    #
    #


@dispatch
def _helmholtz_kernel(
    x: NumpyArray,
    kernel_x: NumpyArray,
    kernel_y: NumpyArray,
    kernel_z: NumpyArray,
    shift: complex,
    /,
    *,
    out: NumpyArray,
):
    """Applies the operator (L+1)^-1 x.

    Args:
        x: The input array. Must have shape (N_x, N_y, N_z).
        kernel_x: The kernel along the x-axis. Must have shape (N_x, 1, 1).
        kernel_y: The kernel along the y-axis. Must have shape (1, N_y, 1).
        kernel_z: The kernel along the z-axis. Must have shape (1, 1, N_z).
        out: The output array. Must have the same shape as x.
    """
    if (kernel_x.shape, kernel_y.shape, kernel_z.shape) != ((x.shape[0], 1, 1), (1, x.shape[1], 1), (1, 1, x.shape[2])):
        raise ValueError("Kernel sizes do not match the input array size")
    _numba_helmholtz_kernel(x.d, kernel_x.d, kernel_y.d, kernel_z.d, shift, out.d)


@dispatch
def _helmholtz_kernel(
    x: CupyArray, kernel_x: CupyArray, kernel_y: CupyArray, kernel_z: CupyArray, shift: complex, /, *, out: CupyArray
):
    """Applies the operator (L+1)^-1 x.

    Args:
        x: The input array. Must have shape (N_x, N_y, N_z).
        kernel_x: The kernel along the x-axis. Must have shape (N_x, 1, 1).
        kernel_y: The kernel along the y-axis. Must have shape (1, N_y, 1).
        kernel_z: The kernel along the z-axis. Must have shape (1, 1, N_z).
        out: The output array. Must have the same shape as x.
    """
    if (kernel_x.shape, kernel_y.shape, kernel_z.shape) != ((x.shape[0], 1, 1), (1, x.shape[1], 1), (1, 1, x.shape[2])):
        raise ValueError("Kernel sizes do not match the input array size")
    numel = x.shape[0] * x.shape[1] * x.shape[2]
    _cupy_helmholtz_kernel(x.d, kernel_x.d, kernel_y.d, kernel_z.d, numel, out.d)


@dispatch
def _inverse_helmholtz_kernel(
    x: NumpyArray,
    kernel_x: NumpyArray,
    kernel_y: NumpyArray,
    kernel_z: NumpyArray,
    shift: complex,
    /,
    *,
    out: NumpyArray,
):
    """Applies the operator (L+1) x.

    Args:
        x: The input array. Must have shape (N_x, N_y, N_z).
        kernel_x: The kernel along the x-axis. Must have shape (N_x, 1, 1).
        kernel_y: The kernel along the y-axis. Must have shape (1, N_y, 1).
        kernel_z: The kernel along the z-axis. Must have shape (1, 1, N_z).
        out: The output array. Must have the same shape as x.
    """
    if (kernel_x.shape, kernel_y.shape, kernel_z.shape) != ((x.shape[0], 1, 1), (1, x.shape[1], 1), (1, 1, x.shape[2])):
        raise ValueError("Kernel sizes do not match the input array size")
    _numba_inverse_helmholtz_kernel(x.d, kernel_x.d, kernel_y.d, kernel_z.d, out.d)


@dispatch
def _inverse_helmholtz_kernel(
    x: CupyArray, kernel_x: CupyArray, kernel_y: CupyArray, kernel_z: CupyArray, shift: complex, /, *, out: CupyArray
):
    """Applies the operator (L+1) x.

    Args:
        x: The input array. Must have shape (N_x, N_y, N_z).
        kernel_x: The kernel along the x-axis. Must have shape (N_x, 1, 1).
        kernel_y: The kernel along the y-axis. Must have shape (1, N_y, 1).
        kernel_z: The kernel along the z-axis. Must have shape (1, 1, N_z).
        out: The output array. Must have the same shape as x.
    """
    if (kernel_x.shape, kernel_y.shape, kernel_z.shape) != ((x.shape[0], 1, 1), (1, x.shape[1], 1), (1, 1, x.shape[2])):
        raise ValueError("Kernel sizes do not match the input array size")
    numel = x.shape[0] * x.shape[1] * x.shape[2]
    _cupy_inverse_helmholtz_kernel(x.d, kernel_x.d, kernel_y.d, kernel_z.d, numel, out.d)


@numba.njit
def _numba_helmholtz_kernel(
    x: np.ndarray, kernel_x: np.ndarray, kernel_y: np.ndarray, kernel_z: np.ndarray, shift: complex, out: np.ndarray
):
    """Applies the operator (L+1)^-1 x."""
    out[:] = x / (kernel_x + kernel_y + kernel_z)


@numba.njit
def _numba_inverse_helmholtz_kernel(
    x: np.ndarray, kernel_x: np.ndarray, kernel_y: np.ndarray, kernel_z: np.ndarray, shift: complex, out: np.ndarray
):
    """Applies the operator (L+1) x."""
    out[:] = x * (kernel_x + kernel_y + kernel_z)


_cupy_helmholtz_kernel = cupy.ElementwiseKernel(
    "T x, T kernel_x, T kernel_y, T kernel_z, int32 numel",
    "T out",
    "out = x / (kernel_x + kernel_y + kernel_z) / (T)numel",
    "helmholtz_kernel",
)

_cupy_inverse_helmholtz_kernel = cupy.ElementwiseKernel(
    "T x, T kernel_x, T kernel_y, T kernel_z, int32 numel",
    "T out",
    "out = x * (kernel_x + kernel_y + kernel_z) / (T)numel",
    "inverse_helmholtz_kernel",
)


def _center(x: Array) -> tuple[Array, float]:
    """Computes the shift to minimize the norm of x

    Returns an Array that represents the shift, and the norm of the shifted
    potential. When ``x`` is an ordinary Array, the returned shift array is just a ConstantArray.
    When ``x`` is a block Array, the returned shift array is a block Array with the same structure as ``x``,
    holding a ConstantArray that represents the shift for each block.
    For block arrays, computes a shift for each block independently.
    """
    if x.gather().imag.min() < 0:  # todo: change to something more efficient
        raise ValueError("Permittivity cannot contain gain")

    r_max = 0.0
    shifted_blocks = np.empty(block_shape(x), dtype=object)
    for idx, block in block_enumerate(x):
        c, r = block.enclosing_circle()
        shifted_blocks[idx] = ConstantArray(c, dtype=block.dtype, shape=block.shape)
        r_max = max(r_max, r)
    return BlockArray.new(shifted_blocks), r_max
