from typing import Callable, Sequence, SupportsIndex
import numpy as np
from scipy.fft import next_fast_len
from numpy.typing import NDArray

from wavesim.engine.array import Array, Backend
from wavesim.engine.blockarray import block_shape, block_iter

boundary_spec = Sequence[tuple[int, int]] | Sequence[int] | int | NDArray[np.integer]


class BoundarySpecs:
    """Class to hold the boundary specifications for padding and periodicity

    The boundary specifications include the widths of the boundaries along each dimension,
    whether the boundaries are periodic, and the padding function to use for non-periodic boundaries.
    The widths can be specified as:

        - a single integer (same padding along all axes)
        - a sequence of integers (different padding along each axis, but same on both sides)
        - a sequence of tuples of integers (different padding on each side of each axis)

    The periodicity can be specified as a sequence of booleans (one for each dimension).
    When absent, it is assumed that all boundaries with zero widths are periodic.

    Args:
        widths: The widths of the boundaries along each dimension.
        periodic: A sequence of booleans indicating whether the boundaries along each dimension are periodic.
            If None, all boundaries with zero widths are assumed to be periodic.
        flexible_widths: If True, the widths of non-periodic boundaries can be automatically increased to enable an efficient fft.
        padding_function: The function to use for padding non-periodic boundaries. For built-in functions, see `pad_zero_pad` and `pad_linear_absorption`.
            A different function can be specified for each dimension by providing a sequence of functions.
        strength: The strength of the absorption, specified in the same units as the permittivity.
            Note: this strongly affects the convergence speed of the simulation!
        This is passed as an additional argument to the padding function, and it is the responsibility of the padding function to use it appropriately.
    """

    def __init__(
        self,
        widths: boundary_spec,
        *,
        periodic: Sequence[bool] | bool | NDArray[np.bool_] | None = None,
        padding_function: Callable | Sequence[Callable],
        flexible_widths: bool = True,
        strength: float = 1.0,
    ):
        w = np.atleast_1d(widths)
        p = np.atleast_1d(periodic) if periodic is not None else None
        fn = np.atleast_1d(np.asarray(padding_function))
        ndim = max((len(w), len(p) if p is not None else 0, len(fn)))

        # expand to 2D array of widths if needed, and validate the input
        self.widths = np.zeros((ndim, 2), dtype=np.int64)
        self.widths[:, :] = w

        self.periodic = tuple(p if p is not None else np.all(self.widths == 0, axis=-1))
        self.widths[self.periodic,] = 0  # ensure periodic boundaries have zero width

        self.padding_function = np.empty(ndim, dtype=np.object_)
        self.padding_function[:] = fn if fn.ndim > 0 else fn.item()

        self.flexible_widths = bool(flexible_widths)
        self.strength = float(strength)
        self.ndim = ndim

    def compute_padded_widths(self, shape: Sequence[int]) -> tuple[tuple[int, ...], tuple[slice, ...]]:
        """Computes the widths of the array including the boundaries

        If `flexible_widths` is True, the widths of non-periodic boundaries are increased to a product of small prime factors to enable efficient FFTs.
        """
        padded_widths = np.asarray(shape, dtype=np.int64) + self.widths.sum(axis=-1)
        if self.flexible_widths:  # todo: not tested
            original_padded_widths = padded_widths.copy()
            for d in range(len(padded_widths)):
                is_periodic = self.periodic[d] if len(self.periodic) > 1 else not self.periodic[0]  # type: ignore
                if not is_periodic:
                    padded_widths[d] = next_fast_len(padded_widths[d])
            extra_padding = padded_widths - original_padded_widths
        else:
            extra_padding = np.zeros_like(padded_widths)

        # Compute the slices for the original array (the ROI)
        p_left = self.widths[:, 0] + extra_padding // 2
        p_right = padded_widths - self.widths[:, 1] - (extra_padding + 1) // 2
        roi_slices = tuple(slice(l, r) for l, r in zip(p_left, p_right))

        return tuple(padded_widths), roi_slices
