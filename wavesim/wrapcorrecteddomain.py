from typing import Callable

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
    ConstantArray,
    BlockArray,
    edges,
)
from wavesim.engine.blockarray import blocked
from wavesim.helmholtzdomain import BasicHelmholtzDomain
from wavesim.utilities import laplace_kernel_1d


class WrapCorrectedHelmholtzDomain(Domain):
    """
    Represents a Helmholtz equation simulation with domain decomposition and wrapping correction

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
        Args:
            permittivity: permittivity (n²) map. Must be a 3-dimensional array of complex float32 or float64.
                Its shape (n_x, n_y, n_z) is used to determine the size of the domain, and the device and datatype are
                used for all operations.
                If this is a ``BlockArray``, the simulation will be split into multiple subdomains corresponding to
                the blocks. For each block, the operations are executed on the same device and datatype as the permittivity block.
                **This function will take ownership of the array and modify it, so it should not be accessed directly anymore**.
            pixel_size: grid spacing (recommended unit: micrometer).
            wavelength: wavelength (recommended unit: micrometer).
            periodic: tuple of 3 booleans indicating whether the domain is periodic in each dimension.
            boundary_width: Number of pixels used for the boundary correction.
        """
        super().__init__(
            pixel_size=pixel_size,
            shape=permittivity.shape,
            allocator=permittivity.factory().to_complex(),
            periodic=periodic,
            wavelength=wavelength,
        )
        _validate_parameters(permittivity, periodic, boundary_width)

        # Count how many wrapping/transfer corrections are needed
        # A wrapping correction is always needed, unless we only have a single subdomain along the axis and that
        # subdomain is periodic.
        # A transfer correction is needed if we have more than one subdomain along the axis.
        #
        n_subdomains = np.array(block_shape(permittivity))
        correction_count = 2 * (n_subdomains > 1)
        self.boundary_widths = np.full((self.ndim, 2), boundary_width, dtype=int)
        self.boundary_widths[correction_count == 0, :] = 0

        # compute wrapping matrix and its norm
        v_wrap, v_wrap_norm = self.make_wrap_matrix(boundary_width)

        # Determine optimum shift to reduce ||V|| and scale so that ||V|| = 0.95
        # The shift is determined per block, the maximum radius is used for the scale.
        # The scaling is adjusted to take into account the boundary correction.
        centers, radius = _center(permittivity)
        radius += v_wrap_norm / self.k02 * sum(correction_count)
        self.subdomains = np.empty(n_subdomains, dtype=object)
        for idx, permittivity_, center_ in block_enumerate(permittivity, centers):
            self.subdomains[idx] = BasicHelmholtzDomain(
                permittivity=permittivity_,
                pixel_size=pixel_size,
                wavelength=wavelength,
                center_radius_override=(center_.value, radius),
            )

            # scale the wrapping correction with same scale as the domains.
        # store a copy of the wrapping correction for each subdomain
        self.scale = self.subdomains.item(0).scale
        v_wrap = v_wrap * self.scale
        self.v_wrap = np.empty((*n_subdomains, self.ndim, 2), dtype=object)
        for template, v_wrap_ in block_iter(permittivity, self.v_wrap):
            v_wrap_[:, 0] = new_like(template, v_wrap)
            v_wrap_[:, 1] = v_wrap_[0, 0].transpose((1, 0))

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
        edge_templates = np.empty(shape=(*self.subdomains.shape, 3, 2), dtype=object)
        for block, edges_ in block_iter(self.subdomains, edge_templates):
            edges_[:, :] = edges(block.B_scat, self.boundary_widths, empty_as_none=True)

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

    def medium(self, x: Array, /, *, buffers, out: Array):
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

        for x_, subdomain_, out_ in block_iter(x, self.subdomains, out):
            subdomain_.medium(x_, out=out_)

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

        for subdomain_, x_, out_ in block_iter(self.subdomains, x, out):
            subdomain_.propagator(x_, out=out_)

    def inverse_propagator(self, x: Array, out: Array):
        """Applies the operator (L+1) x .

        This operation is not needed for the Wavesim algorithm, but is provided for testing purposes,
        and can be used to evaluate the residue of the solution.
        """
        if not x.is_full:
            copy(x, out=out)
            x = out

        for subdomain_, x_, out_ in block_iter(self.subdomains, x, out):
            subdomain_.inverse_propagator(x_, out=out_)

    def make_wrap_matrix(self, boundary_width: int) -> tuple[np.ndarray, float]:
        """Make the matrices for the wrapping correction

        Args:
            boundary_width: number of pixels in the boundary

        Returns:
            wrapping correction matrix of size n_boundary × n_boundary
            and the norm of that matrix
        """
        if boundary_width == 0:
            return np.zeros((0, 0), dtype=np.float64), 0.0

        # construct the kernel
        kernel_section = laplace_kernel_1d(self.pixel_size, boundary_width * 6 + 1)

        # construct a non-cyclic convolution matrix that computes the wrapping artifacts only
        wrap_matrix = np.zeros((boundary_width, boundary_width), dtype=np.float64)
        for r in range(boundary_width):
            size = r
            wrap_matrix[r, :] = kernel_section[boundary_width - size : 2 * boundary_width - size]

        return wrap_matrix, np.linalg.norm(wrap_matrix, ord=2).item()


def _center(x: Array) -> tuple[Array, float]:
    """Computes the shift to minimize the norm of x

    Returns an Array that represents the shift, and the norm of the shifted
    potential. When ``x`` is an ordinary Array, the returned shift array is just a ConstantArray.
    When ``x`` is a block Array, the returned shift array is a block Array with the same structure as ``x``,
    holding a ConstantArray that represents the shift for each block.
    For block arrays, computes a shift for each block independently.
    """
    r_max = 0.0
    shifted_blocks = np.empty(block_shape(x), dtype=object)
    for idx, block in block_enumerate(x):
        c, r = block.enclosing_circle(enforce_gain_free=True)
        shifted_blocks[idx] = ConstantArray(c, dtype=block.dtype, shape=block.shape)
        r_max = max(r_max, r)
    return BlockArray.new(shifted_blocks), r_max


def _validate_parameters(permittivity, periodic, boundary_width):
    if boundary_width < 0:
        raise ValueError("boundary_width must be non-negative")

    for block in block_iter(permittivity):
        if any(boundary_width > 0.5 * s for s, p in zip(block.shape, periodic) if p is False):
            raise ValueError(
                f"Domain boundary of {boundary_width} is too large for the given domain size {permittivity.shape}"
            )

    if boundary_width == 0 and max(block_shape(permittivity)) > 1:
        raise ValueError("Cannot have subdomains or non-periodic boundaries if boundary_width is 0")
