<a id="root-label"></a>

# WaveSim

<!-- NOTE: README.MD IS AUTO-GENERATED FROM DOCS/SOURCE/README.RST. DO NOT EDIT README.MD DIRECTLY. -->

## What is WaveSim?

WaveSim is a tool to simulate the propagation of waves in complex, inhomogeneous structures. Whereas most available solvers use the popular finite difference time domain (FDTD) method [[1](#id28), [2](#id22), [3](#id17), [4](#id16)], WaveSim is based on the modified Born series (MBS) approach, which has lower memory requirements, no numerical dispersion, and is faster as compared to FDTD  [[5](#id18), [6](#id24)].

This package [[7](#id26)] is a Python implementation of the MBS approach. It solves three kinds of time-harmonic (single-frequency) wave problems:

* the **Helmholtz equation** (scalar waves), in arbitrarily large media through domain decomposition [[8](#id14)];
* **Maxwell’s equations** for non-magnetic and non-birefringent materials (vector electromagnetic waves);
* the **acoustic wave equation** with heterogeneous sound speed, density and absorption.

With this framework, we simulated a complex 3D structure of a remarkable $320\times 320\times 320$ wavelengths $\left( 3.28\cdot 10^7 \right)$ in size in just $45$ minutes by solving over two GPUs. This represents a factor of $1.95$ increase over the largest possible simulation on a single GPU without domain decomposition.

When using WaveSim in your work, please cite:

> [[5](#id18)] [Osnabrugge, G., Leedumrongwatthanakun, S., & Vellekoop, I. M. (2016). A convergent Born series for solving the inhomogeneous Helmholtz equation in arbitrarily large media. *Journal of Computational Physics, 322*, 113-124.](https://doi.org/10.1016/j.jcp.2016.06.034)

> [[8](#id14)] [Mache, S., & Vellekoop, I. M. (2025). Domain decomposition of the modified Born series approach for large-scale wave propagation simulations. *Journal of Computational Physics*, 114619.](https://doi.org/10.1016/j.jcp.2025.114619)

If you use the code in your research, please cite this repository as well [[7](#id26)].

Examples and documentation for this project are available at [Read the Docs](https://wavesim.readthedocs.io/en/latest/) [[9](#id25)]. For more information (and to participate in the forum for discussions, queries, and requests), please visit our website [www.wavesim.org](https://www.wavesim.org/).

## Requirements

* [Python 3.11 or newer](https://www.python.org/downloads/).
* **An NVIDIA GPU with a CUDA 12 driver**, on Linux or Windows. WaveSim uses [CuPy](https://cupy.dev/) (package `cupy-cuda12x`) for GPU acceleration, and CuPy is installed as a required dependency.
* Without a GPU, simulations can run on the CPU by passing `use_gpu=False` (see [Checking the installation](#check-installation)). This is much slower, and CuPy must still be installed. macOS is not supported, because CuPy has no CUDA build for it.

## Installation

Install WaveSim using pip (or uv), from [PyPi](https://pypi.org/project/wavesim/):

> ```shell
> [uv] pip install wavesim
> ```

For the latest development version, install from the cloned repository and navigate to the directory:

> ```shell
> git clone https://github.com/IvoVellekoop/wavesim_py.git
> cd wavesim_py
> ```

Then install WaveSim and its dependencies in one of the following ways. We recommend working in a virtual environment to avoid conflicts with other packages.

* [1. Using uv](#uv-installation) (recommended)
* [2. Using pip](#pip-installation)
* [3. Using conda](#conda-installation)

All three install WaveSim itself from the cloned folder, plus its dependencies (SciPy, Numba and CuPy). The optional `dev` extra adds matplotlib, which the examples and the live `display` option use, and pytest for running the tests.

<a id="uv-installation"></a>

### 1. **Using uv**

1. **Install** [uv](https://docs.astral.sh/uv/getting-started/installation/).
2. **Create a virtual environment and install WaveSim** with the `dev` extra:
   > ```shell
   > uv sync --extra dev
   > ```
3. **Run scripts** inside that environment with `uv run`, for example:
   > ```shell
   > uv run python examples/helmholtz_1d_analytical.py
   > ```

<a id="pip-installation"></a>

### 2. **Using pip**

1. **Create a virtual environment and activate it** (optional but recommended)
   * First, [create a virtual environment](https://docs.python.org/3/library/venv.html#creating-virtual-environments) using the following command:
     > ```shell
     > python -m venv path/to/venv
     > ```
   * Then, activate the virtual environment. The command depends on your operating system and shell ([How venvs work](https://docs.python.org/3/library/venv.html#how-venvs-work)):
     > ```shell
     > source path/to/venv/bin/activate    # for Linux
     > path/to/venv/Scripts/activate.bat   # for Windows (cmd)
     > path/to/venv/Scripts/Activate.ps1   # for Windows (PowerShell)
     > ```
2. **Install WaveSim** from the cloned folder. The `-e` (editable) option makes changes to the code take effect without reinstalling:
   > ```shell
   > pip install -e ".[dev]"
   > ```

<a id="conda-installation"></a>

### 3. **Using conda**

If you do not have conda yet, we recommend [Miniconda](https://docs.anaconda.com/miniconda/), a much lighter counterpart of Anaconda.

1. **Create and activate a conda environment** with a supported Python version:
   > ```shell
   > conda create -n wavesim "python>=3.11"
   > conda activate wavesim
   > ```
2. **Install WaveSim** into it with pip, from the cloned folder:
   > ```shell
   > pip install -e ".[dev]"
   > ```

<a id="check-installation"></a>

## Checking the installation

1. **Check that CuPy finds your GPU**. This prints the number of CUDA devices, which should be at least 1:
   > ```shell
   > python -c "import cupy; print(cupy.cuda.runtime.getDeviceCount())"
   > ```

   If this fails, the CUDA driver is missing or too old, or the installed CuPy package does not match your CUDA version. The [CuPy installation guide](https://docs.cupy.dev/en/stable/install.html) explains how to resolve this.
2. **Run an example**:
   > ```shell
   > python examples/helmholtz_1d_analytical.py
   > ```

   It compares a simulation with the analytical solution and plots both.
3. **No GPU?** Every simulation function takes `use_gpu=False` to run on the CPU instead.

## Running a Helmholtz simulation

The scripts in the `examples` [directory](https://github.com/IvoVellekoop/wavesim_py/tree/main/examples) show the basic steps needed to run a simulation, for 1D, 2D and 3D problems (see [Examples](#examples-list)).

The `simulate()` function solves the Helmholtz equation, or Maxwell’s equations (see [Running a Maxwell simulation](#maxwell-section)). It needs just four inputs:

* `permittivity`: the refractive index distribution squared (a 3-dimensional array on a regular grid),
* `sources`: list of sources,
* `wavelength` `:float`: wavelength in vacuum, in micrometer (μm),
* `pixel_size` `:float`: pixel size in micrometer (μm).

[Listing 1.1](#helmholtz-1d-analytical) shows a simple example of a 1D problem with a homogeneous medium ([helmholtz_1d_analytical.py](https://github.com/IvoVellekoop/wavesim_py/blob/main/examples/helmholtz_1d_analytical.py)) to explain these and other inputs.

<a id="helmholtz-1d-analytical"></a>
```python
"""
Helmholtz 1D analytical test
============================
Test to compare the result of WaveSim to analytical results.
Compare 1D free-space propagation with analytic solution.
"""

# sphinx_gallery_thumbnail_path = '_static/helmholtz_1d_analytical.png'

import numpy as np
from time import time

from wavesim.utilities.create_source import point_source
from wavesim.simulate import simulate
from wavesim.utilities import all_close, analytical_solution, relative_error, plot_computed_and_reference

# Parameters
wavelength = 0.5  # wavelength in micrometer (μm)
pixel_size = wavelength / 10  # pixel size in micrometer (μm)

# Create a refractive index map
sim_size = 128  # size of simulation domain in x direction in micrometer (μm)
n_size = (int(sim_size / pixel_size), 1, 1)  # We want to set up a 1D simulation, so y and z are 1.
permittivity = np.ones(n_size, dtype=np.complex64)  # permittivity (refractive index squared) of 1

# Create a point source at the center of the domain
source_values, source_position = point_source(
    position=[sim_size // 2, 0, 0],  # source center position in the center of the domain in micrometer (μm)
    pixel_size=pixel_size,
)

# Run the wavesim iteration and get the computed field
print("Running simulation...")
start = time()
u, iterations, residual_norm = simulate(
    permittivity=permittivity,
    sources=[(source_values, source_position)],
    wavelength=wavelength,
    pixel_size=pixel_size,
    boundary_width=5,  # Boundary width in micrometer (μm)
    periodic=(False, True, True),  # Periodic boundary conditions in the y and z directions
)
sim_time = time() - start
print(f"Time {sim_time:2.2f} s; Iterations {iterations}; Time per iteration {sim_time / iterations:.4f} s")
print(f"(Residual norm {residual_norm:.2e})")

# Compute the analytical solution
c = np.arange(0, sim_size, pixel_size)
c = c - c[source_position[0]]
u_ref = analytical_solution(c, wavelength)

# Compute relative error with respect to the analytical solution
re = relative_error(u, u_ref)
print(f"Relative error with reference: {re:.2e}")

# Plot the results
plot_computed_and_reference(u, u_ref, pixel_size, re)

threshold = 1.0e-3
assert re < threshold, f"Relative error higher than {threshold}"
assert all_close(u, u_ref, rtol=4e-2)
```

Apart from `permittivity`, `sources`, `wavelength` and `pixel_size`, all parameters have defaults. All parameters are listed below, with their default values where defined.

* `permittivity`: 3-dimensional array with the refractive index squared in the x, y, and z directions. It may be complex: a positive imaginary part means absorption. To set up a 1 or 2-dimensional problem, set the size of the other dimension(s) to 1.
* `sources`: list of sources, where each source is a tuple `(values, position)`.
  * `values`: array of complex numbers containing the source values. For the Helmholtz equation it is a 3D array, no larger than `permittivity.shape`.
  * `position`: the position of the source’s first element, in pixels. 3 integers `(x, y, z)` for the Helmholtz equation; 4 integers `(polarization axis, x, y, z)` for Maxwell’s equations (see [Running a Maxwell simulation](#maxwell-section)).

  The functions in `wavesim.utilities.create_source` (`point_source`, `plane_wave`, `gaussian_beam`) build such tuples from positions and sizes given in micrometers.
* `wavelength` `:float`: wavelength in vacuum, in micrometer (μm).
* `pixel_size` `:float`: pixel size in micrometer (μm), the same in x, y and z. It must be smaller than half the wavelength in the medium with the highest refractive index (an error is raised otherwise); a warning is given above a third of that wavelength. We recommend a quarter of that wavelength or less.
* `boundary_width` `: float = 1.`: width of the absorbing boundaries in micrometer (μm). The boundaries are added on the outside of the domain defined by `permittivity`.
* `periodic` `: tuple[bool, bool, bool] = (False, False, False)`: for each dimension, whether the simulation is periodic (`True`) or not (`False`). In a periodic dimension the field wraps around the domain and no absorbing boundary is added. Use `True` for the dimensions of size 1 in 1D and 2D problems.
* `use_gpu` `: bool = True`: if `True`, compute on the GPU with CuPy; if `False`, compute on the CPU with NumPy.
* `n_domains` `: tuple[int, int, int] = None`: number of subdomains in each direction for domain decomposition (`None` for a single domain). Helmholtz equation only: not implemented for Maxwell’s equations.
* `max_iterations` `: int = 100000`: maximum number of iterations.
* `threshold` `: float = 1.e-6`: threshold for the residual norm for stopping the iteration.
* `alpha` `: float = 0.75`: relaxation parameter for the preconditioned Richardson method.
* `full_residuals` `: bool = False`: when `True`, returns a list of the residuals for all iterations. Otherwise, only returns the residual for the final iteration.
* `crop_boundaries` `: bool = True`: if `True`, crop the absorbing boundaries off the returned field.
* `callback` `: Optional[Callable] = None`: function that is called after each iteration, as `callback(domain, iteration, x, residual_norm, **kwargs)`. It returns `True` to continue or `False` to stop the iteration (see [helmholtz_simulate.py](https://github.com/IvoVellekoop/wavesim_py/blob/main/examples/helmholtz_simulate.py)). If given, it replaces the live display.
* `pseudo_propagation_distance` `: float = None`: a distance in wavelengths. If given, the number of iterations is set so that the field propagates this far from the sources [[5](#id18)], instead of being set by `max_iterations`; the `threshold` can still stop the iteration earlier.
* `display` `: bool = False`: if `True`, show a live matplotlib plot of the field and the convergence during the simulation (requires matplotlib). Further options: `display_component` (field component to show for Maxwell’s equations: 0, 1, 2 for Ex, Ey, Ez; default 0), `display_cross_section` (relative position 0–1 of the plane shown for 3D fields; default 0.5), `display_update_interval` (redraw every N iterations; default 500) and `display_show_convergence` (also plot the residual; default `True`).

The `simulate()` function returns the field, the number of iterations, and the residual norm.

* `u` `: np.ndarray`: the field in the simulation domain. Dimensions of size 1 are removed when `crop_boundaries=True`.
* `iterations` `: int`: number of iterations taken.
* `residual_norm` `: float|[float, ...]`: norm of the residual at convergence if `full_residuals=False`, or list of the norms of the residuals at every iteration.

<a id="maxwell-section"></a>

## Running a Maxwell simulation

The same `simulate()` function solves Maxwell’s equations when any source has a **4-element position** `(polarization axis, x, y, z)`, where the polarization axis is 0, 1 or 2 for a source polarized along x, y or z. The source values are then a 4D array, and the returned field has the three components Ex, Ey and Ez along its first axis. All other inputs and units are the same as for the Helmholtz equation.

```python
import numpy as np
from wavesim import simulate
from wavesim.utilities.create_source import point_source

wavelength = 1.0                  # μm
pixel_size = wavelength / 8       # μm
n = 1.5                           # refractive index of the medium
permittivity = np.full((160, 160, 1), n**2, dtype=np.complex64)  # 20 μm x 20 μm, 2D

# y-polarized point source in the centre: position is (polarization axis, x, y, z) in μm
source_values, source_position = point_source(position=[1, 10, 10, 0], pixel_size=pixel_size)

E, iterations, residual_norm = simulate(
    permittivity=permittivity,
    sources=[(source_values, source_position)],
    wavelength=wavelength,
    pixel_size=pixel_size,
    boundary_width=3.0,           # μm
    periodic=(False, False, True),
)
print(E.shape)                    # (3, 160, 160): Ex, Ey, Ez
```

[maxwell_simulate.py](https://github.com/IvoVellekoop/wavesim_py/blob/main/examples/maxwell_simulate.py) and [maxwell_2d_create_medium.py](https://github.com/IvoVellekoop/wavesim_py/blob/main/examples/maxwell_2d_create_medium.py) show complete examples with a Gaussian beam and a structured medium.

## Running an acoustic simulation

The `simulate_acoustic()` function solves the time-harmonic acoustic wave equation. **It works in SI units**: metres, seconds, Hz, kg/m³. Instead of a permittivity it takes three material arrays of the same 3D shape:

* `rho`: density (kg/m³),
* `c`: speed of sound (m/s),
* `a`: absorption coefficient (Np/m),

together with the `frequency` (Hz) and the `pixel_size` (m). The field has four components, the particle velocities vx, vy, vz and the pressure p, so a source position always has 4 elements `(component, x, y, z)` in pixels, with component 0, 1, 2 for a velocity source and 3 for a pressure source.

```python
import numpy as np
from wavesim import simulate_acoustic

frequency = 1000.0                # Hz
pixel_size = 0.0148               # m (one hundredth of the wavelength in water)
shape = (2000, 1, 1)              # 29.6 m, 1D

rho = np.full(shape, 1000.0, dtype=np.float32)   # density, kg/m³
c = np.full(shape, 1480.0, dtype=np.float32)     # speed of sound, m/s
a = np.zeros(shape, dtype=np.float32)            # absorption, Np/m

# pressure point source in the centre: position is (component, x, y, z) in pixels,
# component 0, 1, 2 = vx, vy, vz and 3 = p
source = (np.ones((1, 1, 1, 1), dtype=np.complex64), (3, 1000, 0, 0))

u, iterations, residual_norm = simulate_acoustic(
    rho=rho, c=c, a=a,
    sources=[source],
    frequency=frequency,
    pixel_size=pixel_size,
    periodic=(False, True, True),
)
p = u[3]                          # pressure; u[0], u[1], u[2] are the velocity components
```

The parameters that differ from `simulate()`:

* `boundary_width` `: float = None`: width of the absorbing boundaries in metres. By default 5 times the longest wavelength (the wavelength at the highest speed of sound).
* `absorbing_type` `: str = "pml-like"`: the absorbing boundary. `"pml-like"` is reflectionless at normal incidence; `"pml-like-angle"` is reflectionless at the angle `tuning_angle_deg` (default 45°) instead, which can suppress reflections of waves that hit the boundary at grazing angles.
* `staggered` `: bool = True`: compute the velocity components on a grid shifted by half a pixel relative to the pressure, which is more accurate for heterogeneous density. `wavesim.utilities.get_staggered_coordinates` gives the positions of the velocity samples.
* `pseudo_propagation_distance` `: float = None`: as for `simulate()`, in wavelengths at the highest speed of sound.
* `display_component` `: int = 3`: the component shown by the live display (3 is the pressure).

`periodic`, `use_gpu`, `max_iterations`, `threshold`, `alpha`, `full_residuals`, `crop_boundaries`, `callback` and the other `display` options work as for `simulate()`. Domain decomposition (`n_domains`) is not available for acoustics.

The returned field `u` has shape `(4, Nx, Ny, Nz)`, with dimensions of size 1 removed when `crop_boundaries=True`.

The scripts in `examples/acoustic_examples` include comparisons with analytical solutions: a water–glass interface in 1D and scattering by a sphere in 3D.

<a id="examples-list"></a>

## Examples

The `examples` directory contains:

* `helmholtz_1d_analytical.py`: 1D free-space propagation compared with the analytical solution.
* `helmholtz_1d_create_medium.py`, `helmholtz_3d_create_source.py`: building media and sources with `wavesim.utilities`.
* `helmholtz_simulate.py`, `maxwell_simulate.py`: every argument of `simulate()`, including a callback.
* `helmholtz_3d_advanced.py`: several sources in a 3D medium with blocks of material, and a callback.
* `helmholtz_3d_import_lens.py`: propagation through a lens loaded from a file.
* `maxwell_2d_create_medium.py`: Maxwell’s equations in a 2D structured medium.
* `run_example.py`, `run_example_gpu_memory.py`: a point source in a random medium, and a test of GPU memory use.
* `wavesim_mat_to_py/`: Helmholtz and Maxwell problems compared with reference solutions from the MATLAB version of WaveSim, including Mie scattering.
* `acoustic_examples/`: acoustic simulations in 1D and 3D, compared with analytical solutions.

## Running the tests

With the `dev` extra installed, run the test suite from the repository folder:

> ```shell
> pytest tests
> ```

or, with uv:

> ```shell
> uv run pytest tests
> ```

Many tests run on both the CPU and the GPU; the GPU tests need a working CuPy installation.

## Getting help and contributing

Questions and discussions are welcome on the forum at [www.wavesim.org](https://www.wavesim.org/). Bugs and feature requests can be reported on the [GitHub issue tracker](https://github.com/IvoVellekoop/wavesim_py/issues). development describes how to set up a development environment and build the documentation.

## License

WaveSim is free software, released under the [GNU Affero General Public License v3.0](https://github.com/IvoVellekoop/wavesim_py/blob/main/LICENSE) (AGPL-3.0). In short, if you distribute a modified version, or offer it to others as a network service, you must make your source code available under the same license.

## Acknowledgements

This work was supported by the European Research Council’s Proof of Concept grant WAVESIM (number 101069402) and a Vici grant (number 21646) by the Dutch Research Council (NWO).

## Conflict of interest statement

The authors declare no conflict of interest.

## References
