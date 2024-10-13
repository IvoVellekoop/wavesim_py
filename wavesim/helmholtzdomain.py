from typing import Sequence, Union

import numpy as np
from scipy import fft
from .domain import Domain
from numpy import ndarray as nd

from .numpyengine import Array, scalar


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
        engine,
        permittivity: nd,
        pixel_size: float,
        wavelength: float,
        boundary_widths: tuple[int, int, int] = (8, 8, 8),
        stand_alone=True,
        Vwrap=None,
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
            stand_alone: if True, the domain performs shifting and scaling of the scattering potential (based on the
                permittivity of this domain alone). In this stand-alone mode, no wrapping corrections are applied,
                 making it equivalent to the original Wavesim algorithm.
                 Set to False when part of a multi-domain, where the all subdomains need to be considered together to
                 compute the shift and scale factors.
            Vwrap: optional wrapping matrix, when omitted and not in stand-alone mode, the matrix will be computed.
            engine: backend for the computations.
        """
        super().__init__(pixel_size, permittivity.shape, engine)
        if permittivity.ndim != 3:
            raise ValueError(f"Permittivity must be 3-dimensional.")
        boundary_widths = np.array(boundary_widths)
        if (2.0 * boundary_widths - self.shape).max() > 0:
            raise ValueError(
                f"Domain boundary of {boundary_widths} is too large for the given domain size {self.shape}"
            )
        if boundary_widths.min() < 0:
            raise ValueError("n_boundary must be non-negative")

        self._boundary_widths = boundary_widths
        self._stand_alone = stand_alone
        self.wavelength = wavelength
        # compute n²·k₀² (the raw scattering potential)
        # also compute the bounding box holding the values of the scattering potential in the complex plane.
        # note: wavelength [pixels] = 1/self.pixel_size, so k=n·2π·self.pixel_size if wavelength is None
        # FIXME: why the minus sign?
        # TODO: move multiplication to scaling step so that it is done only once

        # compute the un-scaled laplacian kernel and the un-scaled wrapping correction matrices
        # This kernel is given by -(px² + py² + pz²), with p_ the Fourier space coordinate
        # We temporarily store the kernel in `propagator_kernel`.
        # The shift and scale functions convert it to 1 / (scale·(L+shift)+1)
        # todo: convert to on-the-fly computation as in MATLAB code so that we don't need to store the kernel
        self._mpx2, kernel_x = self._laplace_kernel(0)  # -px², will be modified to scale · (-px² + shift) + 1
        self._mpy2, kernel_y = self._laplace_kernel(1)  # -py², will be modified to scale · (-py²)
        self._mpz2, kernel_z = self._laplace_kernel(2)  # -pz², will be modified to scale · (-pz²)
        self._propagator_kernel = None  # will be initialized in  'initialize_scale' function

        # Compute wrapping correction matrices
        self._Vwrap = [
            (_make_wrap_matrix(kernel_x, boundary_widths[0])),
            (_make_wrap_matrix(kernel_y, boundary_widths[1])),
            (_make_wrap_matrix(kernel_z, boundary_widths[2])),
        ]

        # Optimize the splitting to minimuze the scattering potential
        # Note: Bscat will still be scaled and shifted and converted to an Array
        self._Bscat = self._engine.allocate(self.shape, (2.0 * np.pi / self.wavelength) ** 2 * permittivity)
        self.shift, v_scat_norm = self._engine.enclosing_circle(self._Bscat)

        # Include the norm of the wrapping matrices
        v_wrap_norm = sum([np.linalg.norm(W, ord=2).item() for W in self._Vwrap if W.size != 0])
        self.scale = 0.95 / (v_scat_norm + v_wrap_norm)

        if stand_alone:
            # When in stand-alone mode, compute scaling factors now.
            self.initialize_scale()

    def inner_product(self, a: Array, b: Array) -> complex:
        """Computes the inner product of two data vectors

        Note:
            The vectors may be represented as multidimensional arrays,
            but these arrays must be contiguous for this operation to work.
            Although it would be possible to use flatten(), this would create a
            copy when the array is not contiguous, causing a hidden performance hit.
        """
        return self._engine.inner_product(a, b)

    def medium(self, x: Array, out: Array):
        """Applies the operator 1-Vscat.

        Note:
            Does not apply the wrapping correction. When part of a multi-domain,
            the wrapping correction is applied by the medium() function of the multi-domain object
            and this function should not be called directly.
        """
        self._engine.multiply(x, self._Bscat, out=out)

    def mix(self, weight_a: float, a: Array, weight_b: float, b: Array, out: Array):
        """Mixes two data arrays and stores the result in the specified array
        This function supports sparse arrays in the first argument.
        """
        self._engine.mix(weight_a, a, weight_b, b, out=out)

    def propagator(self, x: Array, out: Array):
        """Applies the operator (L+1)^-1 x."""
        self._engine.convolve(x, self._propagator_kernel, out=out)

    def inverse_propagator(self, x: Array, out: Array):
        """Applies the operator (L+1) x .

        This operation is not needed for the Wavesim algorithm, but is provided for testing purposes,
        and can be used to evaluate the residue of the solution.
        It is not optimized (using div, which may be slow)
        """
        self._engine.deconvolve(x, self._propagator_kernel, out=out)

    def initialize_scale(self):
        """Shift and scale the scattering potential and propagator kernel."""

        # _Bscat currently holds Vraw and still needs to be scaled and shifted
        # B = 1 - scale·(k0² · V-shift) = (1+scale·shift) -scale·V
        offset = 1.0 + self.scale * self.shift
        self._engine.scale(-self.scale, self._Bscat, offset=offset, out=self._Bscat)
        self._mpx2 = self.scale * self._mpx2 + offset
        self._mpy2 = self.scale * self._mpy2
        self._mpz2 = self.scale * self._mpz2

        # compute propagator kernel
        self._propagator_kernel = self._engine.allocate(self.shape, 1.0 / (self._mpx2 + self._mpy2 + self._mpz2))

        # scale wrapping corrections and convert them to Arrays
        self._Vwrap = [self._engine.allocate(W.shape, self.scale * W) for W in self._Vwrap]

    def compute_corrections(self, x: Array, out: tuple[Array, ...]):
        """Computes the edge corrections by multiplying the first and last pixels of each line with
        the Vwrap matrix.

        The corrections are stored in out
        """
        edges = self._engine.edges(x, self._boundary_widths)
        return [self._engine.matmul(self._Vwrap[dd], edges[dd], axis=dd / 2, out=out[dd]) for dd in range(6)]

    def apply_corrections(self, wrap_corrections: Sequence[Array], transfer_corrections: Sequence[Array], x: Array):
        """Apply wrapping/transfer corrections

        Transfer corrections correspond to a contribution from neighboring domains, and are added
        to the current domain. Wrap corrections correct for the periodicity of the fft. They are
        subtracted from the domain. In this case, there is an additional factor of -1 because
        this function is called from `medium`, which applies 1-V instead of V.
        Therefore, transfer corrections are now subtracted, and wrap corrections are added.


        # todo: implement transfer from one engine to another

        :param x: data to which the corrections are applied. Operation is always in-place
        :param wrap_corrections: list of 6 corrections for wrap-around (may contain None for periodic boundary)
        :param transfer_corrections: list of 6 corrections coming from neighboring segments (may contain None for
                                     end of domain)
        """
        edges = self._engine.edges(x, self._boundary_widths)
        for dd in range(6):
            if wrap_corrections[dd] is not None:
                self._engine.add(edges[dd], wrap_corrections[dd], out=edges[dd])
            elif transfer_corrections[dd] is not None:
                self._engine.subtract(edges[dd], transfer_corrections[dd], out=edges[dd])

    def _laplace_kernel(self, dim):
        """Compute the Fourier-domain kernel for the Laplace operator in the given dimension"""

        # original way (introduces wrapping artifacts in the kernel)
        # return -self.coordinates_f(dim) ** 2

        # new way: uses exact Laplace kernel in real space, and returns Fourier transform of that
        x = self.coordinates(dim, "periodic")
        if x.size == 1:
            return np.array(0.0, dtype=np.float64), np.zeros((1, 1, 1))

        x = x * np.pi / self.pixel_size
        c = np.cos(x)
        s = np.sin(x)
        x_kernel = 2.0 * c / x**2 - 2.0 * s / x**3 + s / x
        x_kernel[0, 0, 0] = 1.0 / 3.0  # remove singularity at x=0
        x_kernel *= -np.pi**2 / self.pixel_size**2
        f_kernel = fft.fftn(x_kernel)
        return -f_kernel.real, -x_kernel


def _make_wrap_matrix(laplace_kernel, n_boundary):
    """Make the matrices for the wrapping correction

    :param laplace_kernel: the kernel for the laplace operator
    :param n_boundary: the size of the correction matrix
    :return: the wrapping correction matrix

    Note: the matrices need may not be identical for the different dimensions if the sizes are different
    Note: uses the temporary storage slot 1 for the intermediate results
    """

    # define a single point source at (0,0,0) and compute the (wrapped) convolution
    # with the forward kernel (L+1)
    kernel_section = laplace_kernel.real.ravel()

    # construct a non-cyclic convolution matrix that computes the wrapping artifacts only
    wrap_matrix = np.zeros((n_boundary, n_boundary), dtype=np.float64)
    for r in range(n_boundary):
        size = r + 1
        wrap_matrix[r, :] = kernel_section[n_boundary - size : 2 * n_boundary - size]
    return wrap_matrix
