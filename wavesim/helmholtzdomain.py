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
    as_complex,
    block_edges,
    block_map,
    block_shape,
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
        # parameter validation
        if permittivity.ndim != 3:
            raise ValueError(f"Permittivity must be 3-dimensional.")
        if any(boundary_width > 0.5 * permittivity.shape[d] for d, p in enumerate(periodic) if p is False):
            raise ValueError(
                f"Domain boundary of {boundary_width} is too large for the given domain size {permittivity.shape}"
            )
        if boundary_width < 0:
            raise ValueError("boundary_width must be non-negative")

        # todo: change to something more efficient
        if permittivity.gather().imag.min() < 0:
            raise ValueError("Permittivity cannot contain gain")
        permittivity = as_complex(permittivity)
        n_subdomains = np.asarray(block_shape(permittivity))

        super().__init__(
            pixel_size=pixel_size,
            shape=permittivity.shape,
            periodic=periodic,
            engine=permittivity.factory(),
        )
        self.wavelength = wavelength

        # Optimize the splitting to minimize the scattering potential
        k02 = (2.0 * np.pi / self.wavelength) ** 2
        scale(k02, permittivity, out=permittivity)  # permittivity = k0² * permittivity

        # Compute along which axes to apply wrapping and transfer corrections
        # A wrapping correction is always needed, unless we only have a single subdomain along the axis and that
        # subdomain is periodic.
        # A transfer correction is needed if we have more than one subdomain along the axis.
        self.local_periodic = (n_subdomains == 1) & np.asarray(periodic)
        self._reduced_transfer = (n_subdomains == 2) & ~np.asarray(periodic)
        self._no_transfer = n_subdomains == 1
        self.boundary_widths = np.full((self.ndim, 2), boundary_width, dtype=int)
        self.boundary_widths[self.local_periodic, :] = 0
        self._wrap_correction_count = 2 * (self.ndim - sum(self.local_periodic))
        self._transfer_correction_count = 2 * self.ndim - 2 * sum(self._no_transfer) - sum(self._reduced_transfer)
        self._total_correction_count = self._wrap_correction_count + self._transfer_correction_count
        if not all(self.local_periodic) and boundary_width == 0:
            raise ValueError("Cannot have subdomains or non-periodic boundaries if boundary_width is 0")

        # compute wrapping matrix and its norm
        V_wrap = _make_wrap_matrix(pixel_size, boundary_width)
        v_wrap_norm = np.linalg.norm(V_wrap, ord=2).item() if V_wrap.size > 0 else 0.0

        # Determine optimum shift to reduce ||V|| and scale so that ||V|| = 0.95
        self.shift, v_scat_norm = _center(permittivity)
        self.scale = -0.95j / (v_scat_norm + v_wrap_norm * self._total_correction_count)

        # Construct the propagator kernel
        # Due to the way we construct it, there may be a small offset at k=0
        # which we need to remove.
        # This same offset needs to be removed from V_wrap, so that the wrapping correction is correct.
        def distribute_V_wrap(x):
            offset = x[0, 0, 0].gather().real.item() / x.size
            x[0, 0, 0] = 0.0
            return new_like(x, self.scale * (V_wrap - offset))

        kernel = _laplace_fourier_kernel(pixel_size, permittivity)  # ≈ -px² -py² -pz²
        self.V_wrap = block_map(kernel, distribute_V_wrap)
        scale(self.scale, self.shift, offset=1.0, out=self.shift)  # shift' = scale * shift + 1
        scale(-self.scale, permittivity, offset=self.shift, out=permittivity)  # 1-V_scat
        scale(self.scale, kernel, offset=self.shift, out=kernel)  # L+1
        divide(1.0, kernel, out=kernel)  # (L+1)⁻¹

        self.B_scat = permittivity
        self.propagator_kernel = as_type(kernel, dtype=permittivity.dtype)

    def allocate_buffers(self) -> dict:
        """Allocate memory for incoming and outgoing edge corrections. These are used in the medium() function."""

        # for each edge of each subdomain, allocate two buffers:
        # edges_out: for storing the computed edge correction
        # transfer_in: for receiving the edge correction from the neighbors.
        # wrapping_in: for receiving the edge correction from the wrapping correction.
        #               These are _references_ to elements of edges_out
        # transfer_out: for sending the edge correction to the neighbor.
        #               These are _references_ to elements of transfer_in
        # store the edges such that:
        # * zip(edges_out, wrapping_in) gives the corrects combination for wrapping correction.
        # * zip(edges_out, transfer_out) gives the correct combinations for transfer
        edge_templates = block_edges(self.B_scat, widths=self.boundary_widths, empty_as_none=True)
        edges_out = np.empty_like(edge_templates)
        transfer_in = np.empty_like(edge_templates)

        # allocate buffers for storing the computed edge corrections
        # and for receiving the edge corrections from the neighbors
        for idx, template in np.ndenumerate(edge_templates):
            if template is None:
                continue  # no edge corrections needed

            d, side = idx[-2:]
            edges_out[idx] = empty_like(template)
            if side == 0:
                is_edge = idx[d] == 0 and not self.periodic[d]
            else:
                is_edge = idx[d] == edge_templates.shape[d] - 1 and not self.periodic[d]
            transfer_in[idx] = None if is_edge else empty_like(template)

        # store references to the edges_out buffers in swapped format so that they can be used
        # as input for the wrapping corrections
        wrapping_in = edges_out[..., ::-1]

        # store references to the transfer_in buffers in shifted format so they can be used
        # as output for copying the transfer corrections to
        transfer_out = np.empty_like(transfer_in)
        for d in range(self.ndim):
            transfer_out[..., d, 0] = np.roll(transfer_in[..., d, 1], shift=1, axis=d)
            transfer_out[..., d, 1] = np.roll(transfer_in[..., d, 0], shift=-1, axis=d)

        wrap_correction_count = np.max(np.sum(wrapping_in != None, axis=(-1, -2)))
        transfer_correction_count = np.max(np.sum(transfer_in != None, axis=(-1, -2)))
        assert (
            wrap_correction_count == self._wrap_correction_count
        ), f"{wrap_correction_count} != {self._wrap_correction_count}"
        assert (
            transfer_correction_count == self._transfer_correction_count
        ), f"{transfer_correction_count} != {self._transfer_correction_count}"
        return {
            "edges_out": edges_out,
            "transfer_in": transfer_in,
            "transfer_out": transfer_out,
            "wrapping_in": wrapping_in,
        }

    def medium(self, x: Array, /, *, buffers, out: Array):
        """Applies the operator 1-Vscat.

        Note:
            Does not apply the wrapping correction. When part of a multi-domain,
            the wrapping correction is applied by the medium() function of the multi-domain object
            and this function should not be called directly.
        """
        x_edges = block_edges(x, widths=self.boundary_widths, empty_as_none=True)
        edges_out = buffers["edges_out"]
        transfer_in = buffers["transfer_in"]
        transfer_out = buffers["transfer_out"]
        wrapping_in = buffers["wrapping_in"]

        for idx, x_edge in np.ndenumerate(x_edges):
            # compute edge correction and copy to neighbors input buffer
            if x_edge is None:
                continue  # no edge correction needed along this dimension
            d, side = idx[-2:]
            V_wrap: Array = self.V_wrap[idx[:-2]]
            if side == 1:
                V_wrap = V_wrap.transpose((1, 0))
            matmul(V_wrap, x_edges[idx], axis=d, out=edges_out[idx])
            if transfer_out[idx] is not None:
                copy(edges_out[idx], out=transfer_out[idx])

        multiply(x, self.B_scat, out=out)

        o_edges = block_edges(out, widths=self.boundary_widths, empty_as_none=True)
        for idx, o_edge in np.ndenumerate(o_edges):
            if transfer_in[idx] is not None:
                subtract(o_edge, transfer_in[idx], out=o_edge)  # or add?
            if wrapping_in[idx] is not None:
                add(o_edge, wrapping_in[idx], out=o_edge)

    def propagator(self, x: Array, out: Array):
        """Applies the operator (L+1)^-1 x."""
        convolve(x, self.propagator_kernel, out=out)

    def inverse_propagator(self, x: Array, out: Array):
        """Applies the operator (L+1) x .

        This operation is not needed for the Wavesim algorithm, but is provided for testing purposes,
        and can be used to evaluate the residue of the solution.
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
    kernel_section = _laplace_kernel_1d(pixel_size, n_boundary * 6 + 1)

    # construct a non-cyclic convolution matrix that computes the wrapping artifacts only
    wrap_matrix = np.zeros((n_boundary, n_boundary), dtype=np.float64)
    for r in range(n_boundary):
        size = r  # + 1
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
    # x_kernel -= np.mean(x_kernel)
    return x_kernel


@dispatch
def _laplace_fourier_kernel(pixel_size: float, template: Array, /) -> Array:
    """Compute the kernel for the Laplace operator

    Returns:
        The kernel for the Laplace operator in real space, the elements at negative positions are wrapped to the end of the array.
    """
    # todo: implement separable array
    ndim = template.ndim
    kernel_3d = zeros_like(template)
    for d, s in enumerate(template.shape):
        kernel_1d = new_like(template, _laplace_kernel_1d(pixel_size, s))
        fft(kernel_1d, axes=(0,), out=kernel_1d)
        add(kernel_3d, kernel_1d.transpose(0, to=d, ndim=ndim), out=kernel_3d)
    return kernel_3d


@dispatch
def _laplace_fourier_kernel(pixel_size: float, template: BlockArray, /) -> BlockArray:
    """Version of _laplace_kernel for block arrays, computes the kernel for each block independently."""
    kernel_blocks = np.empty_like(template.blocks)
    for block_index, block in np.ndenumerate(template.blocks):
        kernel_blocks[block_index] = _laplace_fourier_kernel(pixel_size, block)
    return BlockArray(kernel_blocks)
