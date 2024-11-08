from typing import Sequence, Iterable

import numpy as np
from numpy.typing import NDArray

from .domain import Domain
from wavesim.engine import (
    Array,
    fft,
    scale,
    dispatch,
    convolve,
    deconvolve,
    multiply,
    ConstantArray,
    BlockArray,
    mix,
    new_like,
    zeros_like,
    add,
    divide,
    as_type,
    edges,
    empty_like,
    matmul,
    copy,
    subtract,
)


# array has methods:
# get: return data as np array
# set: set data from np array or scalar
# mix: replace data by α·self + β·y. Has option for specifying an offset index for array y (which can be smaller than x)
# convolve: fast convolution with specified kernel
# edges: return 6-tuple with edge slices of specified width
# matmul: matrix multiplication with specified matrix along specified axis


class HelmholtzDomain(Domain):
    """Represents a single domain of the simulation.

    The `Domain` object encapsulates all data that is stored on a single computation node
    (e.g. a GPU or a node in a cluster), and provides methods to perform the basic operations
    that the Wavesim algorithm needs.

    Note:
        Domain currently works only for the Helmholtz equation and the PyTorch backend.
        If we want to have further functionality, this class should be refactored.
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
        """Construct a domain object with the given permittivity and allocate memory.

        Note: the permittivity array is stored in one of the temporary memory slots and will be overwritten during
              processing. This means that no copy is kept (to save memory), and the data should not be used after
              calling this function.
        Note: all operations performed on this domain will use the same pytorch device and data type as the
              permittivity array.

        Args:
            permittivity: permittivity (n²) map. Must be a 3-dimensional array of complex float32 or float64.
                Its shape (n_x, n_y, n_z) is used to determine the size of the domain, and the device and datatype are
                used for all operations. *The domain will take ownership of this array, so it cannot be used afterwards*
            pixel_size: grid spacing (in wavelength units).
            wavelength: wavelength in micrometer (um).
            periodic: tuple of 3 booleans indicating whether the domain is periodic in each dimension.
            boundary_width: Number of pixels used for the boundary correction.
        """

        if permittivity.ndim != 3:
            raise ValueError(f"Permittivity must be 3-dimensional.")
        if any(boundary_width > 0.5 * permittivity.shape[d] for d, p in enumerate(periodic) if p is False):
            raise ValueError(
                f"Domain boundary of {boundary_width} is too large for the given domain size {permittivity.shape}"
            )
        if boundary_width < 0:
            raise ValueError("boundary_width must be non-negative")

        # todo: change to something more efficient
        assert permittivity.gather().imag.min() >= 0, "Permittivity cannot contain gain"

        super().__init__(
            pixel_size=pixel_size,
            shape=permittivity.shape,
            periodic=periodic,
            engine=permittivity.factory(),
        )

        self.boundary_width = int(boundary_width)
        self.wavelength = wavelength

        # Optimize the splitting to minimize the scattering potential
        k02 = (2.0 * np.pi / self.wavelength) ** 2
        scale(k02, permittivity, 0.0, out=permittivity)  # permittivity = k0² * permittivity

        # Include the norm of the wrapping matrices
        v_wrap_norm = 0  # sum([np.linalg.norm(W, ord=2).item() for W in Vwrap if W.size != 0])
        self.shift, v_scat_norm = _center(permittivity)
        self.scale = -0.95j / (v_scat_norm + v_wrap_norm)
        scale(self.scale, self.shift, 1.0, out=self.shift)  # shift' = scale * shift + 1

        # apply shift and scale to both B and L
        # B = 1 - scale · (k0²·permittivity-shift) = -scale · (k0²·permittivity) + shift'
        # L + 1 = 1 + scale · (laplace_kernel+shift) = scale · laplace_kernel + shift'
        # compute propagator kernel (L+1)⁻¹
        #
        mix(-self.scale, permittivity, 1.0, self.shift, out=permittivity)
        self.B_scat = permittivity

        kernel = _laplace_fourier_kernel(pixel_size, permittivity)  # ≈ -px² -py² -pz²
        mix(self.scale, kernel, 1.0, self.shift, out=kernel)
        divide(1.0, kernel, out=kernel)
        self.propagator_kernel = as_type(kernel, dtype=permittivity.dtype)

        # Compute wrapping correction matrices and initialize domain(s)
        V_wrap = _make_wrap_matrix(pixel_size, self.boundary_width)
        p_blocks = (
            permittivity.blocks
            if isinstance(permittivity, BlockArray)
            else np.array(permittivity, dtype=object).reshape((1,) * self.ndim)
        )

        # allocate memory for incoming and outgoing edge corrections
        # we don't need a correction for periodic boundaries if there is only on domain along that dimension
        domains = np.empty(shape=p_blocks.shape, dtype=object)
        widths = np.full((self.ndim, 2), self.boundary_width)
        no_correction = np.asarray(tuple(p and domains.shape[d] == 1 for d, p in enumerate(self.periodic)), dtype=bool)
        widths[no_correction, :] = 0

        for idx, p in np.ndenumerate(p_blocks):
            domains[idx] = _BoundaryCorrection(p, widths, V_wrap)

        # set the neighbors for each domain
        for idx, dom in np.ndenumerate(domains):
            for d, p in enumerate(self.periodic):
                last = domains.shape[d] - 1
                if p and idx[p] == 0:
                    dom.neighbors[d][0] = last
                elif idx[p] > 0:
                    dom.neighbors[d][1] = idx[p] - 1
                if p and idx[p] == last:
                    dom.neighbors[d][1] = 0
                elif idx[p] < last:
                    dom.neighbors[d][1] = idx[p] + 1

        self.domains: NDArray[_BoundaryCorrection] = domains

    def medium(self, x: Array, out: Array):
        """Applies the operator 1-Vscat.

        Note:
            Does not apply the wrapping correction. When part of a multi-domain,
            the wrapping correction is applied by the medium() function of the multi-domain object
            and this function should not be called directly.
        """
        for d in self.domains.flat:
            d.compute_corrections(x)
        multiply(x, self.B_scat, out=out)
        for d in self.domains.flat:
            d.apply_corrections(x)

    def propagator(self, x: Array, out: Array):
        """Applies the operator (L+1)^-1 x."""
        convolve(x, self.propagator_kernel, out=out)

    def inverse_propagator(self, x: Array, out: Array):
        """Applies the operator (L+1) x .

        This operation is not needed for the Wavesim algorithm, but is provided for testing purposes,
        and can be used to evaluate the residue of the solution.
        It is not optimized (using div, which may be slow)
        """
        deconvolve(x, self.propagator_kernel, out=out)


def _make_wrap_matrix(pixel_size: float, n_boundary: int) -> np.ndarray:
    """Make the matrices for the wrapping correction

    Args:
        pixel_size
        n_boundary: number of pixels in the boundary

    Returns:
        wrapping correction matrix of size n_boundary × n_boundary
    """
    # construct the kernel
    kernel_section = _laplace_kernel_1d(pixel_size, n_boundary * 4 + 1)

    # construct a non-cyclic convolution matrix that computes the wrapping artifacts only
    wrap_matrix = np.zeros((n_boundary, n_boundary), dtype=np.float64)
    for r in range(n_boundary):
        size = r + 1
        wrap_matrix[r, :] = kernel_section[n_boundary - size : 2 * n_boundary - size]

    return wrap_matrix


@dispatch
def _center(x: Array, /) -> tuple[Array, float]:
    """Computes the shift to minimize the norm of x

    Returns an Array that represents the shift, and the norm of the shifted
    potential. When ``x`` is an ordinary Array, the returned shift array is just a ConstantArray.
    When ``x`` is a block Array, the returned shift array is a block Array with the same structure as ``x``,
    holding a ConstantArray that represents the shift for each block.
    """
    c, r = x.enclosing_circle()
    return ConstantArray(c, dtype=x.dtype, shape=x.shape), r


@dispatch
def _center(x: BlockArray, /) -> tuple[Array, float]:
    """Version of _center for block arrays, computes a shift for each block independently."""
    shifted_blocks = np.empty_like(x.blocks)
    r_max = 0.0
    for block_index, block in np.ndenumerate(x.blocks):
        shifted_blocks[block_index], r = _center(block)
        r_max = max(r_max, r)

    return BlockArray(shifted_blocks), r_max


def _laplace_kernel_1d(pixel_size: float, length: int) -> np.ndarray:
    """Compute the kernel for the Laplace operator

    Returns:
        The kernel for the Laplace operator in real space, the elements at negative positions are wrapped to the end of the array.
    """

    # original way (introduces wrapping artifacts in the kernel)
    # return -self.coordinates_f(dim) ** 2

    # new way: uses exact Laplace kernel in real space, and returns Fourier transform of that
    # todo: step at array boundary may cause artifacts
    x = np.fft.ifftshift(np.arange(-np.floor(length / 2), np.ceil(length / 2), dtype=np.float64)) * np.pi
    if x.size == 1:
        return x  # = [0.0]

    # todo: simplify code below
    c = np.cos(x)
    s = np.sin(x)
    x_kernel = 2.0 * c / x**2 - 2.0 * s / x**3 + s / x
    x_kernel[0] = 1.0 / 3.0  # remove singularity at x=0
    x_kernel *= -np.pi**2 / pixel_size**2

    # subtract mean, so that we force laplacian of a constant to be 0
    x_kernel -= np.mean(x_kernel)
    return x_kernel


@dispatch
def _laplace_fourier_kernel(pixel_size: float, permittivity: Array, /) -> Array:
    """Compute the kernel for the Laplace operator

    Returns:
        The kernel for the Laplace operator in real space, the elements at negative positions are wrapped to the end of the array.
    """
    # todo: implement separable array
    ndim = permittivity.ndim
    kernel_3d = zeros_like(permittivity)
    for d, s in enumerate(permittivity.shape):
        kernel_1d = new_like(permittivity, _laplace_kernel_1d(pixel_size, s))
        fft(kernel_1d, axes=(0,), out=kernel_1d)
        add(kernel_3d, kernel_1d.transpose(0, to=d, ndim=ndim), out=kernel_3d)
    return kernel_3d


@dispatch
def _laplace_fourier_kernel(pixel_size: float, permittivity: BlockArray, /) -> BlockArray:
    """Version of _laplace_kernel for block arrays, computes the kernel for each block independently."""
    kernel_blocks = np.empty_like(permittivity.blocks)
    for block_index, block in np.ndenumerate(permittivity.blocks):
        kernel_blocks[block_index] = _laplace_fourier_kernel(pixel_size, block)
    return BlockArray(kernel_blocks)


class _BoundaryCorrection:
    """Helper class for storing boundary correction information and computing/applying the corrections"""

    def __init__(self, template: Array, widths: np.array, V_wrap: np.ndarray):
        edge_templates = edges(template, widths=widths)
        self.edges_in = [empty_like(t) if t.size > 0 else None for t in edge_templates]
        self.edges_out = [empty_like(t) if t.size > 0 else None for t in edge_templates]
        self.neighbors = np.empty((len(edge_templates) // 2, 2), dtype=object)
        self.widths = widths
        self.V_wrap_left = new_like(template, V_wrap)
        self.V_wrap_right = new_like(template, np.transpose(V_wrap))

    def compute_corrections(self, x: Array):
        """Computes the edge corrections by applying each edge with the wrapping matrix.
        Then transfer the corrections to the neighbors"""
        x_edges = edges(x, self.widths)
        for dd, edge_out in enumerate(self.edges_out):
            if edge_out is None:
                continue
            if dd % 2 == 0:
                matmul(self.V_wrap_left, x_edges[dd], axis=dd // 2, out=edge_out)
            else:
                matmul(self.V_wrap_right, x_edges[dd], axis=dd // 2, out=edge_out)
            neighbor: _BoundaryCorrection = self.neighbors[dd // 2, dd % 2]
            if neighbor is not None:
                copy(edge_out, neighbor.edges_in[dd])

    def apply_corrections(self, x: Array):
        """Apply wrapping/transfer corrections

        Transfer corrections correspond to a contribution from neighboring domains, and are added
        to the current domain. Wrap corrections correct for the periodicity of the fft. They are
        subtracted from the domain. In this case, there is an additional factor of -1 because
        this function is called from `medium`, which applies 1-V instead of V.
        Therefore, transfer corrections are now subtracted, and wrap corrections are added.

        """
        x_edges = edges(x, self.widths)
        for dd, x_edge in enumerate(x_edges):
            if out_edge := self.edges_out[dd] is not None:  # wrap corrections
                add(x_edge, out_edge, out=x_edges)
            if in_edge := self.edges_in[dd] is not None:  # transfer corrections
                subtract(x_edge, in_edge, out=x_edge)
