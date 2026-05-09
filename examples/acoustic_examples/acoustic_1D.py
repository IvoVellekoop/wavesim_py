"""
1D Acoustic Simulation 

"""

import numpy as np
import matplotlib.pyplot as plt
from time import time

from wavesim import simulate_acoustic
 
# =====================================================================
# 1. SIMULATION PARAMETERS
# =====================================================================

frequency = 1000.0          # Hz
pixel_size = 0.0148    # meters
domain_length = 1.48*100    # meters  

rho_water = 1000       # kg/m³  (density)
rho_glass = 4500
rho_air   = 1.225
c_air     = 343
c_water = 1480    # m/s    (speed of sound)
c_glass = 2500
a_water = 1.15e-6     # Np/m   

# =====================================================================
# 2. BUILD MATERIAL ARRAYS  
# =====================================================================
Nx = int(np.ceil(domain_length / pixel_size))
grid_shape = (Nx,1,1)
half = Nx // 2  

rho = np.empty(grid_shape, dtype=np.float64)
c   = np.empty(grid_shape, dtype=np.float64)
a   = np.empty(grid_shape,  dtype=np.float64)  

# First half 
rho[:half, :, :] = rho_water
c[:half, :, :]   = c_water
a[:half, :, :] = a_water

# Second half 
rho[half:, :, :] = rho_water
c[half:, :, :]   = c_water
a[half:, :, :] = a_water


# =====================================================================
# 3. DEFINE THE SOURCE
# =====================================================================
# Point source on the pressure component (index 3 in the
# 4-component state vector [vx, vy, vz, p]).
source_data = np.zeros((1, 1, 1, 1), dtype=np.complex128)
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
    alpha=0.75,
    max_iterations=10000000,
    boundary_width=100*10,
    threshold=1.0e-5,
    crop_boundaries=True,
    sponge = True,
    display = True,
    display_component = 3,
    display_update_interval = 100,
    display_show_convergence = True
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

# Spatial coordinate axis
x = np.arange(p_field.shape[0]) * pixel_size

# Calculate Acoustic Impedance (Z = rho * c)
# rho and c were defined with shape (Nx, 1, 1), so squeeze to 1D
impedance = rho.squeeze() * c.squeeze()

# Calculate numerical field impedance Z = |p| / |v|
Z_field = np.abs(p_field) / (np.abs(vx_field) )

# --- Plot pressure ---
plt.figure(figsize=(10, 4))
plt.plot(x, np.real(p_field), 'b-', linewidth=1.2, label='real(p)')
plt.ylabel('Pressure (Pa)')
plt.xlabel('Distance (m)')
plt.title(f'1D Acoustic Simulation — Pressure (f = {frequency/1000} kHz)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

# --- Plot velocity ---
plt.figure(figsize=(10, 4))
plt.plot(x, np.real(vx_field), 'r-', linewidth=1.2, label='real(vx)')
plt.ylabel('Velocity (m/s)')
plt.xlabel('Distance (m)')
plt.title('1D Acoustic Simulation — Velocity')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

# --- Plot acoustic impedance ---
plt.figure(figsize=(10, 4))
plt.plot(x, Z_field, 'k-', linewidth=1.5, label='Z_field = |p| / |v|')
plt.plot(x, impedance, 'r--', linewidth=1.5, label='Theoretical Z = $\\rho \\cdot c$')
plt.ylabel('Acoustic Impedance (Rayls)')
plt.xlabel('Distance (m)')
plt.title('Numerical Acoustic Impedance')
# Restrict the y-axis to ignore the singularity spike at the source (which goes to infinity)
plt.ylim(0, np.max(impedance) * 1.5)
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.show()
