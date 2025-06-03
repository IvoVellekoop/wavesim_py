from typing import Callable, Sequence

import numpy as np

from wavesim.domain import Domain
from wavesim.engine import (
    Array,
    as_complex,
    block_shape,
    scale,
    block_iter,
    new_like,
    block_edges,
    empty_like,
    block_enumerate,
    matmul,
    copy,
    multiply,
    subtract,
    add,
    fft,
    ifft,
    ifft_normalization,
    ConstantArray,
    BlockArray,
)
from wavesim.engine.array import Factory
from wavesim.utilities import laplace_kernel_1d


class DomainControllerV:
    """Domain controller that implements multi-domain correction through the medium operator."""

    def __init__(self, domains, periodic: Sequence[bool], boundary_width: int, pixel_size: float):
        """

        Args:
            allocator: factory of a BlockArray
            periodic:
            boundary_width:
        """
        self.domains = domains
        self.periodic = periodic
        self.ndim = len(self.domains[0].shape)

        # Compute counter for norm of wrapping matrix to determine the scale factor
        # 2 per axis with more than 1 subdomain
        correction_count = 2 * (np.asarray(self.domains.shape) > 1)

        # A wrapping correction is always needed, unless we only have a single subdomain along the axis and that
        # subdomain is periodic.
        # A transfer correction is needed if we have more than one subdomain along the axis.
        if any(correction_count) and boundary_width == 0:
            raise ValueError("Cannot have subdomains or non-periodic boundaries if boundary_width is 0")
        self.boundary_widths = np.full((self.ndim, 2), boundary_width, dtype=int)
        self.boundary_widths[correction_count == 0, :] = 0

        # compute wrapping matrix and its norm
        self.v_wrap = _make_wrap_matrix(pixel_size, boundary_width)
        self.v_norm = np.linalg.norm(self.v_wrap, ord=2).item() * sum(correction_count) if boundary_width > 0 else 0.0


class WrapCorrectedDomain(Domain):
    """
    Represents a domain with wrapping correction using V_wrap.
    Child classes implement the Helmholtz or Maxwell equations.
    """

    def __init__(
        self,
        *,
        shape: tuple[int, ...],
        propagator_kernel: Callable,
        inverse_propagator_kernel: Callable,
        permittivity: Array,
        pixel_size: float,
        wavelength: float,
        allocator: Factory,
        periodic: tuple[bool, ...],
        boundary_width: int,
    ):
        """Construct a domain object with the given permittivity and allocate memory.

        Note: the permittivity array is stored in one of the temporary memory slots and will be overwritten during
              processing. This means that no copy is kept (to save memory), and the data should not be used after
              calling this function.
        Note: all operations performed on this domain will use the same device and data type as the
              permittivity array.

        Args:
            permittivity: permittivity (n²) map. Must be a 3-dimensional array of complex float32 or float64.
                Its shape (n_x, n_y, n_z) is used to determine the size of the domain, and the device and datatype are
                used for all operations. *The domain will take ownership of this array, so it cannot be used afterward.
            pixel_size: grid spacing (in wavelength units).
            wavelength: wavelength in micrometer (um).
            periodic: tuple of 3 booleans indicating whether the domain is periodic in each dimension.
            boundary_width: Number of pixels used for the boundary correction.
        """
        super().__init__(
            pixel_size=pixel_size,
            shape=shape,
            periodic=periodic,
            allocator=allocator,
            wavelength=wavelength,
        )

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
        #
        edge_templates = block_edges(self.B_scat, widths=self.boundary_widths, empty_as_none=True)
        edges_out = np.empty_like(edge_templates)
        transfer_in = np.empty_like(edge_templates)
        for idx, template in np.ndenumerate(edge_templates):
            if template is None:
                continue  # no edge corrections needed

            d, side = idx[-2:]
            edges_out[idx] = empty_like(template)
            is_edge = idx[d] == (0 if side == 0 else edge_templates.shape[d] - 1) and not self.periodic[d]
            transfer_in[idx] = None if is_edge else empty_like(template)

        # store references to the edges_out buffers in swapped format so that they can be used
        # as input for the wrapping corrections
        wrapping_in = edges_out[..., ::-1]

        # store references to the transfer_in buffers in shifted format,
        # so they can be used as output for copying the transfer corrections to
        transfer_out = np.empty_like(transfer_in)
        for d in range(self.ndim):
            transfer_out[..., d, 0] = np.roll(transfer_in[..., d, 1], shift=1, axis=d)
            transfer_out[..., d, 1] = np.roll(transfer_in[..., d, 0], shift=-1, axis=d)

        return {
            "edges_out": edges_out,
            "transfer_in": transfer_in,
            "transfer_out": transfer_out,
            "wrapping_in": wrapping_in,
        }

    def medium(self, x: Array, /, *, out: Array):
        """Applies the operator 1-V_scat.

        Note:
            Does not apply the wrapping correction. When part of a multi-domain,
            the wrapping correction is applied by the medium() function of the multi-domain object
            and this function should not be called directly.
        """
        edges_out = buffers["edges_out"]
        transfer_in = buffers["transfer_in"]
        transfer_out = buffers["transfer_out"]
        wrapping_in = buffers["wrapping_in"]

        # compute edge correction and copy to neighbors input buffer
        x_edges = block_edges(x, widths=self.boundary_widths, empty_as_none=True)
        o_edges = block_edges(out, widths=self.boundary_widths, empty_as_none=True)
        for idx, x_, v_wrap_, out_, t_out_ in block_enumerate(x_edges, self.v_wrap, edges_out, transfer_out):
            if x_ is not None:
                matmul(v_wrap_, x_, axis=idx[-2], out=out_)
                if t_out_ is not None:
                    copy(out_, out=t_out_)

        multiply(x, self.B_scat, out=out)

        for t_in_, w_in_, out_ in block_iter(transfer_in, wrapping_in, o_edges):
            if t_in_ is not None:
                subtract(out_, t_in_, out=out_)
            if w_in_ is not None:
                add(out_, w_in_, out=out_)

    def propagator(self, x: Array, out: Array):
        """Applies the operator (L+1)^-1 x."""
        if not x.is_full:
            copy(x, out=out)
            x = out

        axes = tuple(range(self.ndim))
        for x_, out_, kernels_ in block_iter(x, out, self.kernels):
            fft(x_, axes=axes, out=out_)
            self.propagator_kernel(out_, *tuple(kernels_), out=out_)
            ifft_normalization(out_, "forward", axes=axes, out=out_)

    def inverse_propagator(self, x: Array, out: Array):
        """Applies the operator (L+1) x .

        This operation is not needed for the Wavesim algorithm, but is provided for testing purposes,
        and can be used to evaluate the residue of the solution.
        """
        if not x.is_full:
            copy(x, out=out)
            x = out

        axes = tuple(range(self.ndim))
        for x_, out_, kernels_ in block_iter(x, out, self.kernels):
            fft(x_, axes=axes, out=out_)
            self.inverse_propagator_kernel(out_, *tuple(kernels_), out=out_)
            ifft_normalization(out_, "forward", axes=axes, out=out_)


def _make_wrap_matrix(pixel_size: float, n_boundary: int) -> np.ndarray:
    """Make the matrices for the wrapping correction

    Args:
        pixel_size
        n_boundary: number of pixels in the boundary

    Returns:
        wrapping correction matrix of size n_boundary × n_boundary
    """
    # construct the kernel
    kernel_section = laplace_kernel_1d(pixel_size, n_boundary * 6 + 1)

    # construct a non-cyclic convolution matrix that computes the wrapping artifacts only
    wrap_matrix = np.zeros((n_boundary, n_boundary), dtype=np.float64)
    for r in range(n_boundary):
        size = r
        wrap_matrix[r, :] = kernel_section[n_boundary - size : 2 * n_boundary - size]

    return wrap_matrix
