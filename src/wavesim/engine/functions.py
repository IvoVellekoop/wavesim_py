from typing import Callable, Sequence, SupportsIndex
import numpy as np
from scipy.fft import next_fast_len
from numpy.typing import NDArray

from wavesim.engine.array import Array, Backend
from wavesim.engine.blockarray import block_shape, block_iter

boundary_spec = Sequence[tuple[int, int]] | Sequence[int] | int | NDArray[np.integer]
# todo: remove this file!
