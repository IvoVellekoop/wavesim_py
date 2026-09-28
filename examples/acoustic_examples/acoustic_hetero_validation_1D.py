"""
1D Acoustic Heterogeneous Simulation — Water/Glass Analytical Validation

Validates the acoustic solver against the analytical solution for a 1D
half-space problem

Analytical results (derived from impedance mismatch):
  Pressure reflection coefficient:  r = (Z2 - Z1) / (Z2 + Z1) = 0.809
  Pressure transmission coefficient: t = 2*Z2 / (Z2 + Z1)     = 1.809
  Energy reflectance:                R = r²                     = 0.654
  Energy transmittance:              T = 4*Z1*Z2 / (Z1+Z2)²    = 0.346
  Energy conservation:               R + T                      = 1.000
"""

import numpy as np
import matplotlib.pyplot as plt
from time import time

from wavesim import simulate_acoustic
from wavesim.utilities import (
    get_staggered_coordinates, 
    acoustic_1d_heterogeneous_pressure_analytical
)


# =====================================================================
# 1. PHYSICAL PARAMETERS
# =====================================================================

frequency = 1000.0       # Hz
omega = 2 * np.pi * frequency

# --- Water (region 1) ---
rho_water = 1000.0       # kg/m³
c_water   = 1480.0       # m/s
Z_water   = rho_water * c_water          # 1.48e6 Pa·s/m
lambda_water = c_water / frequency       # 1.48 m
k_water = 2 * np.pi * frequency / c_water

# --- Glass (region 2) ---
rho_glass = 2500.0       # kg/m³
c_glass   = 5600.0       # m/s
Z_glass   = rho_glass * c_glass          # 1.40e7 Pa·s/m
lambda_glass = c_glass / frequency       # 5.60 m
k_glass = 2 * np.pi * frequency / c_glass

# --- Absorptivity (none, for clean analytical comparison) ---
a_water = 0.0
a_glass = 0.0

# --- Grid ---
ppw        = 150 # Ultra fine grid to find correct peaks. 
pixel_size = lambda_water / ppw         

# --- Domain: 3 wavelengths water + 3 wavelengths glass ---
n_water  = 3            # wavelengths in water region
n_glass  = 3            # wavelengths in glass region
L_water  = n_water * lambda_water        # 14.8 m
L_glass  = n_glass * lambda_glass        # 56.0 m

Nx_water = int(np.round(L_water / pixel_size))   # pixels in water
Nx_glass = int(np.round(L_glass / pixel_size))   # pixels in glass
Nx       = Nx_water + Nx_glass                   # total pixels

grid_shape = (Nx, 1, 1)

print("=" * 60)
print("  1D Water–Glass Heterogeneous Acoustic Validation")
print("=" * 60)
print(f"  Frequency          : {frequency:.0f} Hz")
print(f"  Pixel size         : {pixel_size*100:.2f} cm")
print(f"  λ_water            : {lambda_water:.2f} m  (k = {k_water:.4f} rad/m)")
print(f"  λ_glass            : {lambda_glass:.2f} m  (k = {k_glass:.4f} rad/m)")
print(f"  Water region       : 0 → {L_water:.1f} m  ({Nx_water} pixels)")
print(f"  Glass region       : {L_water:.1f} → {L_water+L_glass:.1f} m  ({Nx_glass} pixels)")
print(f"  Total grid         : {Nx} pixels")

# =====================================================================
# 2. BUILD MATERIAL ARRAYS
# =====================================================================
rho = np.empty(grid_shape, dtype=np.float32)
c   = np.empty(grid_shape, dtype=np.float32)
a   = np.zeros(grid_shape, dtype=np.float32)

# Water: pixels 0 … Nx_water-1
rho[:Nx_water, :, :] = rho_water
c  [:Nx_water, :, :] = c_water

# Glass: pixels Nx_water … Nx-1
rho[Nx_water:, :, :] = rho_glass
c  [Nx_water:, :, :] = c_glass

# =====================================================================
# 3. ANALYTICAL SOLUTION
# =====================================================================
x = np.arange(Nx) * pixel_size      # physical positions [m]
x_int = L_water

p_ref, r_coeff, t_coeff = acoustic_1d_heterogeneous_pressure_analytical(
    x=x,
    frequency=frequency,
    c1=c_water,
    rho1=rho_water,
    c2=c_glass,
    rho2=rho_glass,
    x_interface=x_int,
    pixel_size=pixel_size
)

# Energy reflectance and transmittance
R_theory = r_coeff ** 2
T_theory = 4 * Z_water * Z_glass / (Z_water + Z_glass) ** 2

print()
print("  ── Analytical Coefficients ──────────────────────────────")
print(f"  Z_water            : {Z_water:.4e} Pa·s/m")
print(f"  Z_glass            : {Z_glass:.4e} Pa·s/m")
print(f"  r (pressure refl.) : {r_coeff:.5f}")
print(f"  t (pressure trans.): {t_coeff:.5f}")
print(f"  R (energy refl.)   : {R_theory:.5f}  ({R_theory*100:.2f}%)")
print(f"  T (energy trans.)  : {T_theory:.5f}  ({T_theory*100:.2f}%)")
print(f"  R + T              : {R_theory + T_theory:.6f}  (should be 1.000000)")

# =====================================================================
# 4. DEFINE THE SOURCE
# =====================================================================
# Unit pressure point source at x=0 (left edge of domain, pixel index 0)
source_data     = np.ones((1, 1, 1, 1), dtype=np.complex64)
source_position = (3, 0, 0, 0)           # component 3 = pressure
sources         = [(source_data, source_position)]

# =====================================================================
# 5. RUN SOLVER
# =====================================================================
# We need the boundary to be thick enough to absorb the longest wavelength
# Glass has lambda = 5.6m, Water has lambda = 1.48m.
# Use 5 wavelengths of glass to ensure perfect absorption on the right side.
boundary_width = 5 * lambda_glass   # physical width in metres (5 wavelengths of glass)
threshold      = 1.0e-8

print()
print("  Running simulate_acoustic ...")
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
    staggered=True,
)
elapsed = time() - start
print(f"  Converged in {iterations} iterations ({elapsed:.2f} s)")
print(f"  Residual norm: {residual_norm:.2e}")

# =====================================================================
# 6. EXTRACT FIELDS
# =====================================================================
# The solver returns physical fields directly (no manual scaling needed).
p_sim  = u[3, :]    # pressure, shape (Nx,)
vx_sim = u[0, :]    # x-velocity (staggered)

# Interface and region indices (after boundary crop, source is at pixel 0)
i_interface = int(np.round(L_water / pixel_size))

# =====================================================================
# 8. NUMERICAL REFLECTANCE AND TRANSMITTANCE
#    Measure RMS amplitude in the interior of each region
#    (skip near-source and near-interface pixels to avoid artefacts)
# =====================================================================
skip_src       = 1 * ppw     # skip near source
skip_interface = 1 * ppw     # skip near interface
skip_boundary  = 1 * ppw     # skip near absorbing boundary

# Water: measure standing wave — extract max and min amplitude
sl_water = slice(skip_src, i_interface - skip_interface)
p_water  = p_sim[sl_water]

A_max = np.max(np.abs(p_water))
A_min = np.min(np.abs(p_water))

# In a standing wave: A_max = (1+r)*A_inc,  A_min = (1-r)*A_inc
r_numerical = (A_max - A_min) / (A_max + A_min)
A_inc_numerical = (A_max + A_min) / 2.0    # estimate of A_inc = p0

# Glass: measure constant transmitted amplitude
sl_glass    = slice(i_interface + skip_interface, len(p_sim) - skip_boundary)
p_glass     = p_sim[sl_glass]
A_trans_avg = np.mean(np.abs(p_glass))

# t_numerical: transmitted amplitude / estimated incident amplitude
t_numerical = A_trans_avg / A_inc_numerical

R_numerical = r_numerical ** 2
T_numerical = (Z_water / Z_glass) * t_numerical ** 2

def rel_err(num, theory):
    return abs(num - theory) / abs(theory)

err_r = rel_err(r_numerical, r_coeff)
err_t = rel_err(t_numerical, t_coeff)
err_R = rel_err(R_numerical, R_theory)
err_T = rel_err(T_numerical, T_theory)

print()
print("  ── Numerical Coefficients (from field amplitudes) ───────")
print(f"  A_max in water     : {A_max:.4e}")
print(f"  A_min in water     : {A_min:.4e}")
print(f"  A_inc (estimate)   : {A_inc_numerical:.4e}")
print(f"  A_trans (glass)    : {A_trans_avg:.4e}")
print(f"  r (numerical)      : {r_numerical:.5f}  (theory: {r_coeff:.5f})")
print(f"  t (numerical)      : {t_numerical:.5f}  (theory: {t_coeff:.5f})")
print(f"  R (numerical)      : {R_numerical:.5f}  (theory: {R_theory:.5f})")
print(f"  T (numerical)      : {T_numerical:.5f}  (theory: {T_theory:.5f})")
print(f"  R + T (numerical)  : {R_numerical + T_numerical:.6f}  (theory: 1.000000)")

print()
print("  ── Validation Summary (Relative Errors) ─────────────────")
print(f"  Reflectance r error: {err_r*100:.4f}%")
print(f"  Transmittance t err: {err_t*100:.4f}%")
print(f"  Energy R error     : {err_R*100:.4f}%")
print(f"  Energy T error     : {err_T*100:.4f}%")


# =====================================================================
# 9. PLOTS
# =====================================================================

# --- Figure 1: Simulated vs Analytical pressure field ---
fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
fig.suptitle(
    f"1D Water–Glass Acoustic Validation  (f = {frequency/1000:.0f} kHz, staggered=True)\n"
    f"Water: 0–{L_water:.1f} m  |  Glass: {L_water:.1f}–{L_water+L_glass:.1f} m",
    fontsize=12
)

ax = axes[0]
ax.plot(x, np.real(p_ref), 'b--', linewidth=1.5, label='Analytical Re(p)', alpha=0.8)
ax.plot(x, np.real(p_sim), 'c-',  linewidth=1.0, label='Simulated  Re(p)', alpha=0.9)
ax.axvline(x_int, color='k', linestyle=':', linewidth=1.5, label=f'Interface x={x_int:.1f}m')
ax.set_ylabel('Pressure (Pa)')
ax.legend(loc='upper right', fontsize=9)
ax.grid(True, alpha=0.3)
ax.fill_betweenx(ax.get_ylim(), 0, x[0], color='gray', alpha=0.15)  # left boundary

ax = axes[1]
ax.plot(x, np.imag(p_ref), 'r--', linewidth=1.5, label='Analytical Im(p)', alpha=0.8)
ax.plot(x, np.imag(p_sim), 'orange', linewidth=1.0, label='Simulated  Im(p)', alpha=0.9)
ax.axvline(x_int, color='k', linestyle=':', linewidth=1.5, label=f'Interface x={x_int:.1f}m')
ax.set_ylabel('Pressure (Pa)')
ax.set_xlabel('Position (m)')
ax.legend(loc='upper right', fontsize=9)
ax.grid(True, alpha=0.3)

plt.tight_layout()

# --- Figure 2: Amplitude envelope ---
fig2, ax2 = plt.subplots(figsize=(12, 4))
ax2.plot(x, np.abs(p_ref), 'b--', linewidth=1.5, label='|p| Analytical', alpha=0.8)
ax2.plot(x, np.abs(p_sim), 'c-',  linewidth=1.0, label='|p| Simulated',  alpha=0.9)
ax2.axvline(x_int, color='k', linestyle=':', linewidth=1.5, label=f'Interface x={x_int:.1f}m')
ax2.axhline(A_max, color='green', linestyle='--', linewidth=1, alpha=0.6, label=f'A_max = {A_max:.2e}')
ax2.axhline(A_min, color='purple', linestyle='--', linewidth=1, alpha=0.6, label=f'A_min = {A_min:.2e}')
ax2.set_xlabel('Position (m)')
ax2.set_ylabel('|Pressure| (Pa)')
ax2.set_title(
    f'Pressure Amplitude  |  R_theory={R_theory:.3f}  T_theory={T_theory:.3f}  '
    f'|  R_num={R_numerical:.3f}  T_num={T_numerical:.3f}'
)
ax2.legend(fontsize=9)
ax2.grid(True, alpha=0.3)
plt.tight_layout()

# --- Figure 3: Reflectance and Transmittance comparison bar chart ---
fig3, ax3 = plt.subplots(figsize=(5, 4))
labels   = ['R (Reflectance)', 'T (Transmittance)']
theory   = [R_theory,   T_theory]
numerical= [R_numerical, T_numerical]
x_pos    = np.arange(len(labels))
width    = 0.35
ax3.bar(x_pos - width/2, theory,    width, label='Analytical', color='steelblue', alpha=0.85)
ax3.bar(x_pos + width/2, numerical, width, label='Numerical',  color='tomato',    alpha=0.85)
ax3.axhline(1.0, color='k', linestyle='--', linewidth=0.8, alpha=0.5)
ax3.set_xticks(x_pos)
ax3.set_xticklabels(labels)
ax3.set_ylim(0, 1.2)
ax3.set_ylabel('Energy fraction')
ax3.set_title('Energy Conservation: R + T = 1')
ax3.legend()
ax3.grid(True, alpha=0.3, axis='y')
errs = [err_R, err_T]
for i, (th, nu, err) in enumerate(zip(theory, numerical, errs)):
    ax3.text(i - width/2, th + 0.02, f'{th:.3f}', ha='center', va='bottom', fontsize=9, color='steelblue')
    ax3.text(i + width/2, nu + 0.02, f'{nu:.3f}\n(err: {err*100:.2f}%)', ha='center', va='bottom', fontsize=9, color='tomato')
plt.tight_layout()

plt.savefig("final_fixed_plot.png")
print("Validation plot saved to final_fixed_plot.png")
