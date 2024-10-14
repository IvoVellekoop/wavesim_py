from typing import Sequence, Optional

import numpy as np
from .domain import Domain
from .helmholtzdomain import HelmholtzDomain
from .numpyengine import Engine, array_like, sparse_data, Array, scalar
from .utilities import partition, combine, list_to_array, is_zero


class MultiArray(Array):
    pass


class MultiDomain(Domain):
    """Class for generating medium (B) and propagator (L+1)^(-1) operators, scaling,
    and setting up wrapping and transfer corrections"""

    def __init__(
        self,
        *,
        engines: Sequence[Engine],
        permittivity: np.ndarray,
        n_domains: tuple[int, int, int],
        pixel_size: float,
        **kwargs,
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
                used for all operations.
            pixel_size: grid spacing (in wavelength units).
            wavelength: wavelength in micrometer (um).
            boundary_widths: Number of pixels used for the boundary correction. Use 0 for periodic boundaries.
            engine: backend for the computations.
            n_domains: number of subdomains in each dimension.
        """

        # Takes the input parameters and returns these in the appropriate format, with more parameters for setting up
        # the Medium (+corrections) and Propagator operators, and scaling
        # (self.n_roi, self.s, self.n_dims, self.boundary_widths, self.boundary_pre, self.boundary_post,
        # self.n_domains, self.domain_size, self.omega, self.v_min, self.v_raw) = (
        #   preprocess(n, pixel_size, n_domains))

        # validata input parameters
        if not permittivity.ndim == 3:
            raise ValueError("The permittivity must be a 3D array")
        if not len(n_domains) == 3:
            raise ValueError("The number of domains must be a 3-tuple")

        super().__init__(pixel_size, permittivity.shape, engine=None)

        # compute domain boundaries in each dimension
        self.domains = np.empty(n_domains, dtype=HelmholtzDomain)

        # distribute the permittivity map over the subdomains.
        # assign engines in a round-robin fashion
        domain_permittivities, self.domain_boundaries = partition(permittivity, n_domains)
        for engine_index, idx in enumerate(np.ndindex(n_domains)):
            self.domains[idx] = HelmholtzDomain(
                permittivity=domain_permittivities[idx],
                pixel_size=pixel_size,
                engine=engines[engine_index % len(engines)],
                stand_alone=False,
                **kwargs,
            )

        # compute the scaling factor
        # apply the scaling to compute the final form of all operators in the iteration
        self.shift = 0.0
        self.scale = min(domain.scale for domain in self.domains.flat)
        for domain in self.domains.flat:
            domain.scale = self.scale
            domain.initialize_scale()

    def inner_product(self, slot_a: int, slot_b: int):
        """Compute the inner product of the fields in slots a and b

        Note:
            Use sqrt(inner_product(slot_a, slot_a)) to compute the norm of the field in slot_a.
            There is a large but inconsistent difference in performance between vdot and linalg.norm.
            Execution time can vary a factor of 3 or more between the two, depending on the input size
            and whether the function is executed on the CPU or the GPU.
        """
        inner_product = 0.0
        for domain in self.domains.flat:
            inner_product += domain.inner_product(slot_a, slot_b)
        return inner_product

    def medium(self, slot_in: int, slot_out: int, mnum=None):
        """Apply the medium operator B, including wrapping corrections.

        Args:
            slot_in: slot holding the input field
            slot_out: slot that will receive the result
            mnum: # of the medium() call in preconditioned iteration.
                  0 for first, 1 for second medium call.
        """

        # compute the corrections for each domain, before applying the medium operator
        domain_edges = [domain.compute_corrections(slot_in) for domain in self.domains.flat]
        domain_edges = list_to_array(domain_edges, 2).reshape(*self.domains.shape, 6)

        # Only applies the operator B=1-Vscat. The corrections are applied in the next step
        for domain in self.domains.flat:
            domain.medium(slot_in, slot_out)

        # apply wrapping corrections. We subtract each correction from
        # the opposite side of the domain to compensate for the wrapping.
        # also, we add each correction to the opposite side of the neighbouring domain
        for idx, domain in enumerate(self.domains.flat):
            x = np.unravel_index(idx, self.domains.shape)
            # for the wrap corrections, take the corrections for this domain and swap them
            wrap_corrections = domain_edges[*x, (1, 0, 3, 2, 5, 4)]

            # for the transfer corrections, take the corrections from the neighbors
            def get_neighbor(edge):
                dim = edge // 2
                offset = -1 if edge % 2 == 0 else 1
                x_neighbor = np.array(x)
                x_neighbor[dim] += offset
                if self.periodic[dim]:
                    x_neighbor = np.mod(x_neighbor, self.domains.shape)
                else:
                    if x_neighbor[dim] < 0 or x_neighbor[dim] >= self.domains.shape[dim]:
                        return None
                return domain_edges[*tuple(x_neighbor), edge - offset]

            transfer_corrections = [get_neighbor(edge) for edge in range(6)]
            domain.apply_corrections(wrap_corrections, transfer_corrections, slot_out)

    def mix(self, weight_a: float, slot_a: int, weight_b: float, slot_b: int, slot_out: int):
        """Mix the fields in slots a and b and store the result in slot_out"""
        for domain in self.domains.flat:
            domain.mix(weight_a, slot_a, weight_b, slot_b, slot_out)

    def propagator(self, slot_in: int, slot_out: int):
        """Apply propagator operators (L+1)^-1 to subdomains/patches of x."""
        for domain in self.domains.flat:
            domain.propagator(slot_in, slot_out)

    def inverse_propagator(self, slot_in: int, slot_out: int):
        """Apply inverse propagator operators L+1 to subdomains/patches of x."""
        for domain in self.domains.flat:
            domain.inverse_propagator(slot_in, slot_out)

    def allocate(self, data: Optional[array_like] = None):
        return MultiArray([(domain.offset, domain.allocate(data)) for domain in self.domains.flat])

    def sparse(self, data: sparse_data) -> MultiArray:
        """Creates a sparse array with the specified values at the specified locations.
        This function splits the data into subdomains and creates a MultiArray object.
        Args:
            data: A tuple of (position, value) pairs, where each position is the starting coordinate of a non-zero block,
                and ``value `` is a scalar or np.ndarray holding the values of the block.
        """
        # first, construct lists for each domain
        domain_data = [[] for _ in self.domains.flat]

        # split the data into subdomains

        for domain in self.domains.flat:
            domain.sparse(data)
        return self._engine.sparse(data, shape=self.shape)

    def add(self, a: Array, b: Array, *, out: Array):
        """Adds two data arrays and stores the result in the specified slot"""
        self._engine.add(a, b, out=out)

    def subtract(self, a: Array, b: Array, *, out: Array):
        """Subtracts two data arrays and stores the result in the specified slot"""
        self._engine.subtract(a, b, out=out)

    def multiply(self, a: Array, b: Array, *, out: Array):
        """Multiplies two data arrays and stores the result in the specified slot"""
        self._engine.multiply(a, b, out=out)

    def scalar_multiply(self, a: complex, b: Array, *, offset: scalar = 0.0, out: Array):
        """Multiplies a data array with a scalar and stores the result in the specified slot"""
        self._engine.scale(a, b, offset=offset, out=out)
