import numpy as np
from wavesim.domain import Domain
from wavesim.engine import Array, scalar, copy, BlockArray, block_iter, Medium
from wavesim.helmholtzdomain import Helmholtz
from wavesim.utilities import laplace_kernel_1d


class HelmholtzSplit(Domain):
    def __init__(
        self,
        permittivity: Medium,
        wavelength: float,
        buffer_width: int = 8,
    ):
        """Helmholtz solver with domain decomposition.

        todo: allow per-GPU allocation

        The buffers for wrapping/transfer corrections are all 3x3x3 matrices that store the corrections for each edge of the domain.
        The coordinates -1 and 1 correspond to the left and right edges of the domains, respectively.
        The `computed_corrections` buffer holds the outgoing correction.
        The `wrapping_in` buffer references elements of the `computed_corrections` buffer, with left and right swapped.
        The `from_neighbor` buffer holds the incoming correction from the neighboring domain.
        The `to_neighbor` buffer references elements of the `from_neighbor` buffer.
            At +1, we have a reference to the left edge of the neighbor on the right.
            At -1, we have a reference to the right edge of the neighbor on the left.

        Args:
            permittivity: The permittivity of the medium.
            wavelength: The wavelength of the light.
            buffer_widths: The width of the buffer regions for the domain decomposition.
                These are used to store the edge corrections. Higher numbers are slower but more accurate.
        """
        super().__init__(
            medium=permittivity,
            vector_shape=permittivity.full_shape,
        )

        self.wavelength = wavelength
        self.k02 = (2.0 * np.pi / self.wavelength) ** 2

        # Compute the wrap correction matrices for all dimensions that need wrap correction
        # To compute the norm of the correction, we multiply the norm of a single matrix by a multiplier
        # (see `norm_multiplier`).
        buffer_widths = np.full((self.ndim,), buffer_width, dtype=int)
        buffer_widths[np.logical_and(self.periodic, np.array(self._medium.n_domains) == 1)] = 0
        self.buffer_widths = tuple(buffer_widths)
        v_wrap = [_make_wrap_matrix(s, w) if w else None for s, w in zip(self._medium.pixel_size, buffer_widths)]
        n_domains = tuple(self._medium.n_domains)
        v_wrap_norm = sum(
            float(norm_multiplier(n, p) * np.linalg.norm(v, ord=2))
            for v, n, p in zip(v_wrap, n_domains, self.periodic)
            if v is not None
        )

        blocks = permittivity.split(radius_offset=v_wrap_norm / self.k02)

        # allocate a regular Helmholtz domain for each block, and store them in a grid
        # also allocate buffers for transfer/wrapping corrections
        self.domains = np.empty_like(blocks, dtype=object)
        self.all_shifts = np.empty_like(blocks, dtype=complex)

        for idx, block in np.ndenumerate(blocks):
            has_right_neighbor = np.logical_or(self.periodic, np.array(idx) + 1 < n_domains)
            has_left_neighbor = np.logical_or(self.periodic, np.array(idx) > 0)
            l_widths = self.buffer_widths * has_left_neighbor
            r_widths = self.buffer_widths * has_right_neighbor

            # create a helmholtz domain for this block, this will scale the block and apply boundaries
            dom = Helmholtz(permittivity=block, wavelength=wavelength)
            dom.allocate_buffers("computed_corrections", self.buffer_widths)
            dom.allocate_buffers("from_neighbor", np.vstack([l_widths, r_widths]).T)
            dom.allocate_buffers("to_neighbor", 0)  # holds references only
            dom.allocate_buffers("wrapping_in", 0)  # holds references only
            self.domains[idx] = dom
            self.all_shifts[idx] = dom.shift
            assert dom.pre_scale == 1.0 and dom.source_scale == -1.0
            self.pre_scale = 1.0
            self.source_scale = -1.0
            self.post_scale = dom.post_scale  # all the same

        for idx, dom in np.ndenumerate(self.domains):
            for d in range(self.ndim):
                if self.buffer_widths[d] == 0:
                    continue  # no buffer regions for this dimension, so no wrap correction needed
                for side in [-1, 1]:
                    diff = np.zeros(self.ndim, dtype=int)
                    diff[d] = side
                    # wrap correction
                    dom.buffers["wrapping_in"][tuple(diff)] = dom.buffers["computed_corrections"][tuple(-diff)]
                    # transfer correction (only if therre is a neighbor in this direction)
                    neighbor_idx = np.array(idx) + diff
                    neighbor: Helmholtz = self.domains[tuple(neighbor_idx % n_domains)]  # type: ignore
                    dom.buffers["to_neighbor"][tuple(diff)] = neighbor.buffers["from_neighbor"][tuple(-diff)]

        # convert the wrap matrices to the backend and scale them by the scale factor
        # also pre-compute the transposes (used for the right hand side corrections)
        # store both as a 3-tuple (0 empty, 1 right, 2=-1 left) for each dimension
        v_wrap_allocated = tuple(self.backend.allocate(v * self.post_scale) if v is not None else None for v in v_wrap)
        v_wrap_transposed = tuple(v.transpose((1, 0)) if v is not None else None for v in v_wrap_allocated)
        self.v_wrap = tuple((None, w, v) for v, w in zip(v_wrap_allocated, v_wrap_transposed))

    def medium(self, x: Array, out: Array):
        """Apply the medium operator, allow for multi-domain correction."""
        if not isinstance(x, BlockArray):
            x = BlockArray(x, boundaries=self._medium.domain_boundaries)
        if not isinstance(out, BlockArray):
            out = BlockArray(out, boundaries=self._medium.domain_boundaries)

        # compute edge corrections (from x to out) and copy to neighbor's input buffer
        block: Domain
        for block, x_ in block_iter(self.domains, x):
            for d in range(self.ndim):
                for s in [-1, 1]:
                    if (v_wrap := self.v_wrap[d][s]) is None:
                        continue  # no buffer region for this dimension, so no wrap correction needed
                    idx = (0,) * d + (s,) + (0,) * (self.ndim - d - 1)
                    correction = block.buffers["computed_corrections"][idx]
                    x_.edge_slice(d, s, v_wrap.shape[0]).matmul(v_wrap, axis=d, out=correction)
                    transfer = block.buffers["to_neighbor"][idx]
                    if transfer is not None:
                        copy(transfer, correction)  # may transfer across GPU devices

        # apply the scattering operator
        self._medium.apply(x, out=out)

        # apply the edge corrections
        for block, out_ in block_iter(self.domains, out):
            for d in range(self.ndim):
                for s in [-1, 1]:
                    out_edge = out_.edge_slice(d, s, self.buffer_widths[d])
                    idx = (0,) * d + (s,) + (0,) * (self.ndim - d - 1)
                    if (transfer := block.buffers["from_neighbor"][idx]) is not None:
                        out_edge.subtract(transfer, out=out_edge)
                    if (wrap := block.buffers["wrapping_in"][idx]) is not None:
                        out_edge.add(wrap, out=out_edge)

    def propagator(self, x: Array, out: Array):
        """Apply the propagator, allow for multi-domain correction."""
        if not isinstance(x, BlockArray):
            x = BlockArray(x, boundaries=self._medium.domain_boundaries)
        if not isinstance(out, BlockArray):
            out = BlockArray(out, boundaries=self._medium.domain_boundaries)
        for domain, x_, out_ in block_iter(self.domains, x, out):
            domain.propagator(x_, out=out_)

    def inverse_propagator(self, x: Array, out: Array):
        """Apply the inverse propagator, allow for multi-domain correction."""
        if not isinstance(x, BlockArray):
            x = BlockArray(x, boundaries=self._medium.domain_boundaries)
        if not isinstance(out, BlockArray):
            out = BlockArray(out, boundaries=self._medium.domain_boundaries)
        for domain, x_, out_ in block_iter(self.domains, x, out):
            domain.inverse_propagator(x_, out=out_)

    def allocate(self, data: np.ndarray | scalar | None, is_complex=True, **kwargs) -> Array:
        """Allocates a new vector for the simulation."""
        # todo: allow different devices for different blocks
        x = self._medium.backend.allocate(data, shape=self.vector_shape, is_complex=is_complex, **kwargs)
        return BlockArray(x, boundaries=self._medium.domain_boundaries)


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
        wrap_matrix[r, :] = kernel_section[n_boundary - r : 2 * n_boundary - r]

    return wrap_matrix


def norm_multiplier(n: int, periodic: bool) -> float:
    """Compute the multiplier for the norm of the wrap and transfer correction matrices.

    The approach is to construct an 2n x 2n block-diagonal matrix with entries ±W and ±W.T
    corresponding to wrapping and transfer to/from each side of each block.
    Then multiply the matrix with its transpose so that it becomes a block matrix with entries W*W.T and pre-factors -1, +1, and +2.
    Now represent this block matrix as a small matrix with only the pre-factors and return the square root of the norm of this.

    For n==1 and p=True, the norm is 0 (no correction needed).
    For n==1 and p=False, the norm is 1 (only wrapping correction).
    For all other combinations, the norm is (slightly) less than 2.0.

    Args:
        n: number of domains in this dimension
        periodic: whether this dimension is periodic
    """
    block_matrix = 2 * np.eye(2 * n) - np.diag(np.ones(2 * n - 2), 2) - np.diag(np.ones(2 * n - 2), -2)
    if periodic:
        block_matrix -= np.diag(np.ones(2), 2 * n - 2) + np.diag(np.ones(2), -2 * n + 2)
    else:
        block_matrix[0, 0] = 1
        block_matrix[-1, -1] = 1
    return float(np.sqrt(np.linalg.norm(block_matrix, ord=2)))
