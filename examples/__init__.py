import numpy as np
from matplotlib import colors
import matplotlib.pyplot as plt

import sys
sys.path.append(".")
from tests import relative_error
from wavesim.utilities import normalize

# Copy these lines to the top of your script in case there is an error due to
# the current working directory being "examples" (happens in some IDEs)
import os
if os.path.basename(os.getcwd()) == "examples":
    os.chdir("..")


def plot_computed(x, pixel_size, normalize_x=True):
    if x.ndim == 1:
        x_range = np.arange(x.shape[0]) * pixel_size
        plt.subplot(211)
        plt.plot(x_range, x.real)
        plt.xlabel(r"$x~(\mu m)$")
        plt.title("Real part")
        plt.grid()

        plt.subplot(212)
        plt.plot(x_range, x.imag)
        plt.xlabel(r"$x~(\mu m)$")
        plt.title("Imaginary part")
        plt.grid()

        plt.tight_layout()
        plt.show()
    else:
        if x.ndim == 2:
            x = x
        elif x.ndim == 3:
            x = x[:, :, x.shape[2] // 2]
        else:
            raise ValueError("x must be 2D or 3D")

        x = np.abs(x)

        if normalize_x:
            min_val = np.min(x)
            x = normalize(x, a=1e-10 if min_val == 0 else 0.01 * min_val)

        extent = np.array([0, x.shape[0], x.shape[1], 0]) * pixel_size
        plt.imshow(x.T, cmap="inferno", extent=extent, norm=colors.LogNorm())
        plt.xlabel(r"$x~(\mu m)$")
        plt.ylabel(r"$y~(\mu m)$")
        cbar = plt.colorbar(fraction=0.046, pad=0.04)
        cbar.ax.set_title(r"$|E|$")
        plt.tight_layout()
        plt.show()
        plt.close('all')


def plot_computed_and_reference(x, x_ref, pixel_size, re=None, normalize_x=True):
    """Plot the computed field x and the reference field x_ref.
    If x and x_ref are 1D arrays, the real and imaginary parts are plotted separately.
    If x and x_ref are 2D arrays, the absolute values are plotted.
    If x and x_ref are 3D arrays, the central slice is plotted.
    If normalize_x is True, the values are normalized to the same range.
    The relative error is (computed, if needed, and) displayed.
    """

    re = relative_error(x, x_ref) if re is None else re
    x_range = np.arange(x.shape[0]) * pixel_size

    if x.ndim == 1 and x_ref.ndim == 1:
        plt.subplot(211)
        plt.plot(x_range, x_ref.real, label="Reference")
        plt.plot(x_range, x.real, label="Computed")
        plt.plot(x_range, x_ref.real - x.real, label="Difference")
        plt.xlabel(r"$x~(\mu m)$")
        plt.legend()
        plt.title(f"Real part (RE = {relative_error(x.real, x_ref.real):.2e})")
        plt.grid()

        plt.subplot(212)
        plt.plot(x_range, x_ref.imag, label="Reference")
        plt.plot(x_range, x.imag, label="Computed")
        plt.plot(x_range, x_ref.imag - x.imag, label="Difference")
        plt.xlabel(r"$x~(\mu m)$")
        plt.legend()
        plt.title(f"Imaginary part (RE = {relative_error(x.imag, x_ref.imag):.2e})")
        plt.grid()

        plt.suptitle(f"Relative error (RE) = {re:.2e}")
        plt.tight_layout()
        plt.show()
    else:
        if x.ndim == 3 and x_ref.ndim == 3:
            x = x[x.shape[0] // 2, ...]
            x_ref = x_ref[x_ref.shape[0] // 2, ...]

        x = np.abs(x)
        x_ref = np.abs(x_ref)
        if normalize_x:
            min_val = min(np.min(x), np.min(x_ref))
            max_val = max(np.max(x), np.max(x_ref))
            a = 1e-10 if min_val == 0 else 0.01 * min_val
            b = 1
            x = normalize(x, min_val, max_val, a, b)
            x_ref = normalize(x_ref, min_val, max_val, a, b)
        else:
            a = None
            b = None

        cmap = "inferno"
        extent = np.array([0, x.shape[0], x.shape[1], 0]) * pixel_size

        plt.figure(figsize=(10, 5))
        plt.subplot(121)
        plt.imshow(x_ref, cmap=cmap, vmin=a, vmax=b, extent=extent)
        plt.colorbar(fraction=0.046, pad=0.04)
        plt.xlabel(r"$x~(\mu m)$")
        plt.ylabel(r"$y~(\mu m)$")
        plt.title("Reference")

        plt.subplot(122)
        plt.imshow(x, cmap=cmap, vmin=a, vmax=b, extent=extent)
        plt.colorbar(fraction=0.046, pad=0.04)
        plt.xlabel(r"$x~(\mu m)$")
        plt.ylabel(r"$y~(\mu m)$")
        plt.title("Computed")

        plt.suptitle(f"Relative error (RE) = {re:.2e}")
        plt.tight_layout()
        plt.show()
