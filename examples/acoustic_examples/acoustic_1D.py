"""
1D Acoustic Simulation
======================

"""

# sphinx_gallery_thumbnail_path = "_static/acoustic_1D.png"

import numpy as np
import matplotlib.pyplot as plt
from time import time

from wavesim import simulate_acoustic
from wavesim.utilities import get_staggered_coordinates

# =====================================================================
# 1. SIMULATION PARAMETERS
# =====================================================================

frequency = 1000.0  # Hz
pixel_size = 0.0148  # meters
domain_length = 1.48 * 100  # meters
boundary_width = 14.8  # meters (boundary width in physical units)
threshold = 1.0e-8

rho_water = 1000  # kg/m³  (density)
rho_glass = 4500
rho_air = 1.225
c_air = 343
c_water = 1480  # m/s    (speed of sound)
c_glass = 2500
a_water = 1.15e-6  # Np/m

# =====================================================================
# 2. BUILD MATERIAL ARRAYS
# =====================================================================
Nx = int(np.ceil(domain_length / pixel_size))
grid_shape = (Nx, 1, 1)
half = Nx // 2

rho = np.empty(grid_shape, dtype=np.float32)
c = np.empty(grid_shape, dtype=np.float32)
a = np.empty(grid_shape, dtype=np.float32)

# First half
rho[:half, :, :] = rho_water
c[:half, :, :] = c_water
a[:half, :, :] = a_water

# Second half
rho[half:, :, :] = rho_water
c[half:, :, :] = c_water
a[half:, :, :] = a_water


# =====================================================================
# 3. DEFINE THE SOURCE
# =====================================================================
# Point source on the pressure component (index 3 in the
# 4-component state vector [vx, vy, vz, p]).
source_data = np.zeros((1, 1, 1, 1), dtype=np.complex64)
source_data[0, 0, 0, 0] = 1.0

# Position
source_position = (3, 0, 0, 0)

sources = [(source_data, source_position)]

# =====================================================================
# 4. RUN SOLVER
# =====================================================================
print("\nRunning simulate_acoustic ...")
start = time()
u, iterations, residual_norm = simulate_acoustic(
    rho=rho,
    c=c,
    a=a,
    sources=sources,
    frequency=frequency,
    pixel_size=pixel_size,
    periodic=(False, True, True),
    use_gpu=True,
    boundary_width=boundary_width,
    threshold=threshold,
    display=True,
    display_update_interval=100,
)
elapsed = time() - start
print(f"  Converged in {iterations} iterations ({elapsed:.2f} s)")
print(f"  Residual norm: {residual_norm:.2e}")

# =====================================================================
# 5. EXTRACT AND PLOT RESULTS
# =====================================================================
# After crop_boundaries + squeeze, u has shape (4, Nx) for a 1D simulation
p_field = u[3, :]

# Velocity components
vx_field = u[0, :]

# Spatial coordinate axis for pressure
x = np.arange(p_field.shape[0]) * pixel_size

# Spatial coordinate axis for staggered velocity
# We use the utility function to accurately get the physical x-coordinates (dim=0)
x_staggered = get_staggered_coordinates(p_field.shape, pixel_size, dim=0).flatten()

# Calculate Acoustic Impedance (Z = rho * c)
# rho and c were defined with shape (Nx, 1, 1), so squeeze to 1D
impedance = rho.squeeze() * c.squeeze()

# Interpolate the staggered velocity back to pixel centers to align with pressure
vx_centered = np.zeros_like(vx_field)
vx_centered[1:] = 0.5 * (vx_field[:-1] + vx_field[1:])
vx_centered[0] = vx_field[0]

# Calculate numerical field impedance Z = |p| / |v| using the aligned velocity
Z_field = np.abs(p_field) / np.abs(vx_centered)

# --- Plot pressure ---
plt.figure(figsize=(10, 4))
plt.plot(x, np.real(p_field), "b-", linewidth=1.2, label="real(p)")
plt.ylabel("Pressure (Pa)")
plt.xlabel("Distance (m)")
plt.title(f"1D Acoustic Simulation — Pressure (f = {frequency/1000} kHz)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

# --- Plot velocity ---
plt.figure(figsize=(10, 4))
plt.plot(x_staggered, np.real(vx_field), "r-", linewidth=1.2, label="real(vx)")
plt.ylabel("Velocity (m/s)")
plt.xlabel("Distance (m)")
plt.title("1D Acoustic Simulation — Velocity")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

# --- Plot acoustic impedance ---
plt.figure(figsize=(10, 4))
plt.plot(x, Z_field, "k-", linewidth=1.5, label="Z_field = |p| / |v|")
plt.plot(x, impedance, "r--", linewidth=1.5, label="Theoretical Z = $\\rho \\cdot c$")
plt.ylabel("Acoustic Impedance (Rayls)")
plt.xlabel("Distance (m)")
plt.title("Numerical Acoustic Impedance")
# Restrict the y-axis to ignore the singularity spike at the source (which goes to infinity)
plt.ylim(0, np.max(impedance) * 1.5)
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.show()
