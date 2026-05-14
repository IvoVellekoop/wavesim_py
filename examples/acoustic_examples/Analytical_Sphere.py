"""
Anderson Analytical vs Simulated Comparison — Sphere Scattering

Compares the numerical acoustic solver against the analytical Mie-series
solution for scattering from a fluid sphere (Anderson, 1950).
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from scipy.special import spherical_jn, spherical_yn, lpmv
from time import time

from wavesim import simulate_acoustic

# =========================================================================
#  HELPER FUNCTIONS (Spherical Bessel / Hankel)
# =========================================================================

def sph_besselj(n, x):
    """Spherical Bessel function of the first kind, j_n(x)."""
    x = np.asarray(x, dtype=np.float64)
    result = np.zeros_like(x, dtype=np.complex128)
    mask = x != 0
    result[mask] = spherical_jn(n, x[mask]).astype(np.complex128)
    if n == 0:
        result[~mask] = 1.0
    return result


def sph_bessely(n, x):
    """Spherical Bessel function of the second kind, y_n(x)."""
    x = np.asarray(x, dtype=np.float64)
    result = np.full_like(x, np.nan, dtype=np.complex128)
    mask = x != 0
    result[mask] = spherical_yn(n, x[mask]).astype(np.complex128)
    return result


def sph_hankel1(n, x):
    """Spherical Hankel function of the first kind, h_n^(1)(x) = j_n + i*y_n."""
    return sph_besselj(n, x) + 1j * sph_bessely(n, x)


def sph_besselj_deriv(n, x):
    """Derivative of spherical Bessel j_n w.r.t. argument."""
    if n == 0:
        return -sph_besselj(1, x)
    else:
        return sph_besselj(n - 1, x) - (n + 1) / np.where(x == 0, 1, x) * sph_besselj(n, x)


def sph_hankel1_deriv(n, x):
    """Derivative of spherical Hankel h_n^(1) w.r.t. argument."""
    if n == 0:
        return -sph_hankel1(1, x)
    else:
        return sph_hankel1(n - 1, x) - (n + 1) / np.where(x == 0, 1, x) * sph_hankel1(n, x)



# =========================================================================
#  PART 1: NUMERICAL SIMULATION
# =========================================================================
print('--- Step 1: Running Numerical Simulation ---')

# -------------------- Simulation options -----------------
PPW = 24
pixel_size = 0.2/PPW
N = int(2.1/pixel_size)
if N % 2 == 0:      # Force N to be odd so a pixel sits exactly at (0,0,0)
    N += 1
frequency = 5000    # Hz
boundary_width = PPW * 5
alpha_solver = 0.75
threshold = 1e-7

# -------------------- Domain & Medium --------------------
Nx, Ny, Nz = N, N, N
grid_shape = (Nx, Ny, Nz)

rho_back = 1000.0;   c_back = 1000.0
rho_sph  = rho_back * 1.5;  c_sph = c_back * 1.5

rho = rho_back * np.ones(grid_shape, dtype=np.float32)
c   = c_back   * np.ones(grid_shape, dtype=np.float32)
a   = np.zeros(grid_shape, dtype=np.float32)

sphere_radius_idx = PPW * 2
sphere_center_idx = np.array([Nx//2, Ny//2, Nz//2])   

X, Y, Z = np.mgrid[0:Nx, 0:Ny, 0:Nz]   
sphere_mask = ((X - sphere_center_idx[0])**2 +
               (Y - sphere_center_idx[1])**2 +
               (Z - sphere_center_idx[2])**2) <= sphere_radius_idx**2

rho[sphere_mask] = rho_sph
c[sphere_mask]   = c_sph

# -------------------- Source definition --------------------
src_offset_idx = PPW * 5       

source_data = np.zeros((1, 1, 1, 1), dtype=np.complex64)
source_data[0, 0, 0, 0] = 1.0

# Position
source_position = (3,
                   Nx//2,                        
                   Ny//2 + src_offset_idx,        
                   Nz//2)                        

sources = [(source_data, source_position)]

# -------------------- Build & Run -------------------------
start = time()
u, iterations, residual_norm = simulate_acoustic(
    rho=rho,
    c=c,
    a=a,
    sources=sources,
    frequency=frequency,
    pixel_size=pixel_size,
    boundary_width= boundary_width,
    periodic=(False, False, False),
    use_gpu=True,
    alpha=alpha_solver,
    max_iterations=100000,
    threshold=threshold,
    crop_boundaries=True,
    sponge = True,
    staggered = True,
    display = True,
    display_component = 3,
    display_update_interval = 20,
    display_show_convergance = True
)
elapsed = time() - start
print(f'Numerical Simulation finished in {elapsed:.2f} s  '
      f'({iterations} iterations, residual {residual_norm:.2e})')

# Extract Central Slice 
p_num_raw = u[3, :, :, :]          
mid_z = Nz // 2                     
p_num_slice = p_num_raw[:, :, mid_z]

# =========================================================================
#  PART 2: ANALYTICAL SOLUTION (Calculated on Simulation Grid)
# =========================================================================
print('--- Step 2: Computing Analytical Solution ---')

# 1. Extract Physical Coordinates 
x_vec = (np.arange(Nx) - Nx//2) * pixel_size
y_vec = (np.arange(Ny) - Ny//2) * pixel_size
Y_grid, X_grid = np.meshgrid(y_vec, x_vec)   

# 2. Physics Parameters
freq_Hz = frequency
omega = 2.0 * np.pi * freq_Hz
R_sphere_m  = sphere_radius_idx * pixel_size
R_source_m  = src_offset_idx * pixel_size

k_out = omega / c_back
k_in  = omega / c_sph
alpha_contrast = (k_in * rho_back) / (k_out * rho_sph)

# 3. Coordinate Setup
r_grid = np.sqrt(X_grid**2 + Y_grid**2)
cos_theta = np.where(r_grid == 0, 0.0, Y_grid / r_grid)

mask_in  = r_grid <= R_sphere_m
mask_out = ~mask_in

# 4. Compute Series
p_anal = np.zeros_like(X_grid, dtype=np.complex128)
p_scat = np.zeros_like(X_grid, dtype=np.complex128)
p_int  = np.zeros_like(X_grid, dtype=np.complex128)
N_max = 50

ka  = k_out * R_sphere_m
kpa = k_in  * R_sphere_m
krs = k_out * R_source_m

P0 = 1.0

for n in range(N_max + 1):
    # Bessel / Hankel values at sphere boundary
    jn_ka  = sph_besselj(n, np.array([ka]))[0]
    djn_ka = sph_besselj_deriv(n, np.array([ka]))[0]
    jn_kpa = sph_besselj(n, np.array([kpa]))[0]
    djn_kpa = sph_besselj_deriv(n, np.array([kpa]))[0]
    hn_ka  = sph_hankel1(n, np.array([ka]))[0]
    dhn_ka = sph_hankel1_deriv(n, np.array([ka]))[0]
    hn_krs = sph_hankel1(n, np.array([krs]))[0]

    # Scattering coefficient An
    num = alpha_contrast * djn_kpa * jn_ka - djn_ka * jn_kpa
    den = dhn_ka * jn_kpa - alpha_contrast * djn_kpa * hn_ka

    inc_coeff = P0 * (1j * k_out / (4.0 * np.pi)) * (2 * n + 1) * hn_krs
    An = inc_coeff * (num / den)

    # Interior coefficient Cn
    num_C = inc_coeff * (jn_ka * dhn_ka - djn_ka * hn_ka)
    Cn = num_C / den

    # Legendre polynomials P_n(cos_theta)  (m=0)
    Pn_vals = lpmv(0, n, cos_theta)

    # Radial functions evaluated on outer / inner grid points
    hn_kr = sph_hankel1(n, k_out * r_grid[mask_out])
    jn_kr = sph_besselj(n, k_in  * r_grid[mask_in])

    p_scat[mask_out] += An * hn_kr * Pn_vals[mask_out]
    p_int[mask_in]   += Cn * jn_kr * Pn_vals[mask_in]

# Incident field (point source Green's function)
dist_src = np.sqrt(X_grid**2 + (Y_grid - R_source_m)**2)
p_inc = P0 * np.exp(1j * k_out * dist_src) / (4.0 * np.pi * dist_src)

# Total analytical field
p_anal[mask_out] = p_inc[mask_out] + p_scat[mask_out]
p_anal[mask_in]  = p_int[mask_in]

print('  Analytical solution computed.')

# =========================================================================
#  PART 3: CALIBRATION (Matching Amplitudes)
# =========================================================================
print('--- Step 3: Calibrating Amplitudes ---')

mag_num  = np.abs(p_num_slice)
mag_anal = np.abs(p_anal)

# Calibrate in quiet zone (y < -0.2 m)
calib_mask = Y_grid < -0.2
scale_factor = np.mean(mag_anal[calib_mask]) / np.mean(mag_num[calib_mask])
mag_num_scaled = mag_num * scale_factor

print(f'  Scale factor = {scale_factor:.6f}')

# =========================================================================
#  PART 4: COMPARISON VISUALIZATION 
# =========================================================================

# --- Source Exclusion Setup ---
lam = c_back / freq_Hz
exclusion_radius = 1.0 * lam
dist_from_src = np.sqrt(X_grid**2 + (Y_grid - R_source_m)**2)
exclusion_mask = dist_from_src < exclusion_radius

# --- Prepare 2D Data ---
plot_num  = mag_num_scaled.copy();  plot_num[exclusion_mask]  = 0
plot_anal = mag_anal.copy();        plot_anal[exclusion_mask] = 0

# --- Calculate Relative Error (%) ---
max_anal_val = np.max(mag_anal[~exclusion_mask])
diff_map  = np.abs(mag_num_scaled - mag_anal)
error_map = 100.0 * diff_map / max_anal_val
error_map[exclusion_mask] = 0

# --- Prepare 1D Profile Data ---
mid_x_idx   = Nx // 2    # 0-based, exact centre pixel (N is odd)
offset_px   = round(lam / pixel_size)
idx_plus    = mid_x_idx + offset_px
idx_minus   = mid_x_idx - offset_px

prof_num_mid   = mag_num_scaled[mid_x_idx, :]
prof_anal_mid  = mag_anal[mid_x_idx, :]

prof_num_plus  = mag_num_scaled[idx_plus, :]
prof_anal_plus = mag_anal[idx_plus, :]

prof_num_minus  = mag_num_scaled[idx_minus, :]
prof_anal_minus = mag_anal[idx_minus, :]

# Common valid mask (exclude near-source and outside ±1 m)
valid_1d = (np.abs(y_vec - R_source_m) >= exclusion_radius) & (np.abs(y_vec) <= 1.0)
y_prof = y_vec[valid_1d]

prof_num_mid   = prof_num_mid[valid_1d]
prof_anal_mid  = prof_anal_mid[valid_1d]
prof_num_plus  = prof_num_plus[valid_1d]
prof_anal_plus = prof_anal_plus[valid_1d]
prof_num_minus  = prof_num_minus[valid_1d]
prof_anal_minus = prof_anal_minus[valid_1d]

# --- GENERATE FIGURES ---
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle('Anderson Sphere Scattering — Analytical vs Numerical Validation',
             fontsize=14, fontweight='bold')

# Shared colour limits for magnitude (based on Analytical max)
max_val = np.max(plot_anal)
clim_range = (0, max_val)

# Helper: draw sphere outline on an axis
def draw_sphere(ax):
    circle = Circle((0, 0), R_sphere_m, fill=False,
                    edgecolor='k', linewidth=1)
    ax.add_patch(circle)

# (a) Scaled Numerical (source zone removed)
ax = axes[0, 0]
im = ax.pcolormesh(y_vec, x_vec, plot_num, shading='auto',
                   cmap='viridis', vmin=clim_range[0], vmax=clim_range[1])
fig.colorbar(im, ax=ax)
ax.set_aspect('equal')
ax.set_title('(a) Scaled Numerical\n(near source removed)')
ax.set_xlabel('y (m)'); ax.set_ylabel('x (m)')
ax.set_xlim(-1, 1); ax.set_ylim(-1, 1)
draw_sphere(ax)

# (b) Analytical (source zone removed)
ax = axes[0, 1]
im = ax.pcolormesh(y_vec, x_vec, plot_anal, shading='auto',
                   cmap='viridis', vmin=clim_range[0], vmax=clim_range[1])
fig.colorbar(im, ax=ax)
ax.set_aspect('equal')
ax.set_title('(b) Analytical\n(near source removed)')
ax.set_xlabel('y (m)'); ax.set_ylabel('x (m)')
ax.set_xlim(-1, 1); ax.set_ylim(-1, 1)
draw_sphere(ax)

# (c) Relative Error
ax = axes[0, 2]
im = ax.pcolormesh(y_vec, x_vec, error_map, shading='auto', cmap='jet')
fig.colorbar(im, ax=ax)
ax.set_aspect('equal')
ax.set_title('(c) Relative Error (%)')
ax.set_xlabel('y (m)'); ax.set_ylabel('x (m)')
ax.set_xlim(-1, 1); ax.set_ylim(-1, 1)
draw_sphere(ax)

# (d) Profile: Middle (x=0)
ax = axes[1, 0]
ax.plot(y_prof, prof_num_mid, 'r-', linewidth=2, label='Numerical')
ax.plot(y_prof, prof_anal_mid, 'k--', linewidth=1.5, label='Analytical')
ax.grid(True, alpha=0.3)
ax.set_title('Profile: Middle (x=0)')
ax.set_xlabel('Distance y (m)'); ax.set_ylabel('|p|')
ax.legend(loc='upper left')
ax.set_xlim(-1, 1)

# (g) Profile: +1λ
ax = axes[1, 1]
ax.plot(y_prof, prof_num_plus, 'r-', linewidth=2, label='Numerical')
ax.plot(y_prof, prof_anal_plus, 'k--', linewidth=1.5, label='Analytical')
ax.grid(True, alpha=0.3)
ax.set_title(r'Profile: +1$\lambda$')
ax.set_xlabel('Distance y (m)'); ax.set_ylabel('|p|')
ax.legend(loc='upper left')
ax.set_xlim(-1, 1)

# (f) Profile: −1λ
ax = axes[1, 2]
ax.plot(y_prof, prof_num_minus, 'r-', linewidth=2, label='Numerical')
ax.plot(y_prof, prof_anal_minus, 'k--', linewidth=1.5, label='Analytical')
ax.grid(True, alpha=0.3)
ax.set_title(r'Profile: −1$\lambda$')
ax.set_xlabel('Distance y (m)'); ax.set_ylabel('|p|')
ax.legend(loc='upper left')
ax.set_xlim(-1, 1)

plt.tight_layout()

plt.show()
