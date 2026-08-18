"""
2D Acoustic Time-Domain Simulation — Transducer

Approach:
    1. Build the multi-material 2D geometry.
    2. Place a point source at the focal point of the spherical lens.
    3. Decompose a broadband pulse into frequency components via FFT.
    4. For each active frequency, run the frequency-domain solver and
       weight the resulting pressure field by the spectral coefficient.
    5. Apply optional Tukey window to suppress Gibbs ringing.
    6. Enforce conjugate symmetry so the IFFT output is real-valued.
    7. Reconstruct the full space–time pressure field via IFFT.
    8. Average pressure on the active element to produce a sensor signal.

Memory-Efficient Design:
    Instead of storing the full (N_y, N_z, N_time) frequency-domain array
    only the active frequency fields are kept
    in a compact array. Time-domain frames are reconstructed on-the-fly
    using a partial inverse DFT during animation generation.

"""

import os
import gc
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter, PillowWriter
from time import time as wall_clock

from wavesim import simulate_acoustic

# =====================================================================
# 1. SIMULATION PARAMETERS
# =====================================================================

# --- Source Pulse ---
source_type     = "N-shape"     # Options: 'Gaussian-modulated', 'N-shape'
f0              = 10.0          # Center / peak frequency (MHz)
bw              = 1.0           # Fractional bandwidth (Gaussian envelope width)
f_grid_max      = 35       # Maximum frequency to solve (MHz)

# --- Time Parameters ---
dt      = 1.0 / (4.0 * f_grid_max)   # Time step (µs) — Nyquist-safe for f_grid_max
T_total = 13                      # Total simulation time (µs) (carefull with time-wrapping) 

# --- Frequency Filtering ---
freq_threshold    = 0.05    # Include freqs whose |spectrum| > this fraction of peak
use_tukey_window  = False    # Apply Tukey (cosine-taper) window to suppress Gibbs ringing
alpha_taper       = 0.4     # Fraction of the band over which the taper rolls off

# --- Spatial Grid ---
PPW          = 4            # Points per wavelength in water at 50 MHz
scale_factor = 1         # Geometry shrinking factor (1 = full size)
boundaries_wl = 50     # Absorbing boundary width in water wavelengths

# --- Solver ---
threshold  = 1.0e-8
use_gpu    = True

# --- Material Properties ---
rho_water   = 998       # kg/m³
c_water     = 1480      # m/s
rho_glass   = 3980
c_glass     = 5900
rho_linio   = 4640      # LiNbO₃ (piezo-active element)
c_linio     = 7331
rho_backing = 13760     # Tungsten-epoxy backing
c_backing   = 2500
a_backing   = 0.002     # Np/µm absorption in backing ( might be function of frequency)

# =====================================================================
# 2. GRID & GEOMETRY CONSTRUCTION
# =====================================================================

# Pixel size is based on 50 MHz wavelength in water
#   λ_water@50MHz = c_water / 50 = 1480/50 = 29.6 µm
pixel_size = (c_water / 50.0) / PPW   # µm

# --- Focal Length Calculation ---
R_lens_real     = 101                       # True lens radius (geometry units)
focal_length_real = R_lens_real * (c_glass / (c_glass - c_water))
vertex_real     = 1 + R_lens_real           # Vertex at Y=1 + radius
ideal_source_real = vertex_real - focal_length_real

# Physical shift required to keep source inside domain
if ideal_source_real < 1:
    shift_Y_real = int(np.ceil(abs(ideal_source_real))) + 1
else:
    shift_Y_real = 0

# --- Grid Dimensions (2D mapped) ---
# N_y covers: glass(17) + lens body(135) + water(56) + active(2)
#           + backing(13) + water padding(10) + Y-shift
# N_z covers: housing diameter(236) + side walls(17+17)
N_y = round((17 + 135 + 56 + 2 + 13 + 10 + shift_Y_real) / scale_factor) * PPW
N_z = round((236 + 17 + 17) / scale_factor) * PPW

# Boundary width in pixels
boundary_width_pixels = PPW * boundaries_wl

print(f"Grid Size: Y={N_y} x Z={N_z}")
print(f"Pixel Size: {pixel_size:.2f} µm")

# --- Build Material Arrays ---
rho_2d = rho_water * np.ones((N_y, N_z), dtype=np.float32)
c_2d   = c_water   * np.ones((N_y, N_z), dtype=np.float32)
a_2d   = np.zeros((N_y, N_z), dtype=np.float32)

# --- Layer positions ---
# Glass starts at Y index corresponding to geometry unit 57 + shift
glass_start   = max(0, PPW * round((57 + shift_Y_real) / scale_factor) - 1)

# Active element (LiNbO₃) starts at geometry unit 208 + shift
active_start  = max(0, PPW * round((208 + shift_Y_real) / scale_factor) - 1)
active_end    = active_start + round(2 / scale_factor) * PPW  # 2 units thick

# Backing material starts right after active element
backing_start = active_end
backing_end   = backing_start + round(13 / scale_factor) * PPW

# Fill glass region (glass_start to active_end)
rho_2d[glass_start:active_end, :] = rho_glass
c_2d[glass_start:active_end, :]   = c_glass

# Fill active element (overwrites the glass in that sub-region)
rho_2d[active_start:active_end, :] = rho_linio
c_2d[active_start:active_end, :]   = c_linio

# Fill backing material
rho_2d[backing_start:backing_end, :] = rho_backing
c_2d[backing_start:backing_end, :]   = c_backing
a_2d[backing_start:backing_end, :]   = a_backing

# =====================================================================
# 3. CYLINDRICAL & SPHERICAL MASKS
# =====================================================================

# --- Cylindrical Masks  ---
circle_radius        = PPW * round(118 / scale_factor)   # Outer housing radius
circle_radius_hole   = PPW * round(5 / scale_factor)     # Central hole radius
circle_radius_active = PPW * round(68 / scale_factor)    # Active element aperture radius
center_z = N_z // 2   # Center of Z axis 

# Build coordinate grids 
Y_g, Z_g = np.mgrid[0:N_y, 0:N_z]

# Outer housing mask: everything outside the housing radius → water
circle_mask = np.abs(Z_g - center_z) >= circle_radius

# Central hole mask: inside the hole → water
circle_mask_hole = np.abs(Z_g - center_z) <= circle_radius_hole

# Active element trim mask: beyond active aperture AND in the active Y-range → water
circle_mask_active = (np.abs(Z_g - center_z) >= circle_radius_active) & (Y_g >= active_start)

# Sensor mask: ring-shaped region on the active element for signal averaging
sensor_mask = ((Y_g >= active_start) & (Y_g < active_end) &
               (np.abs(Z_g - center_z) > circle_radius_hole) &
               (np.abs(Z_g - center_z) < circle_radius_active))

# Free coordinate grids — no longer needed
del Y_g, Z_g

# Apply cylindrical masks to carve geometry
# Outer housing → water
rho_2d[circle_mask] = rho_water
c_2d[circle_mask]   = c_water

# Central hole → water
rho_2d[circle_mask_hole] = rho_water
c_2d[circle_mask_hole]   = c_water
a_2d[circle_mask_hole]   = 0.0

# Active element aperture trim → water
rho_2d[circle_mask_active] = rho_water
c_2d[circle_mask_active]   = c_water
a_2d[circle_mask_active]   = 0.0

# Free mask arrays that are no longer needed
del circle_mask, circle_mask_hole, circle_mask_active

# --- Spherical Lens Mask (2D slice of sphere) ---
sphere_radius = PPW * round(101 / scale_factor)
sphere_center_Y = max(0, PPW * round((1 + shift_Y_real) / scale_factor) - 1)
sphere_center = np.array([sphere_center_Y, center_z])

# Reconstruct coordinate grids for sphere mask only
Y_g_s, Z_g_s = np.mgrid[0:N_y, 0:N_z]
sphere_mask = ((Y_g_s - sphere_center[0])**2 + (Z_g_s - sphere_center[1])**2
               <= sphere_radius**2)
del Y_g_s, Z_g_s

# Lens cavity → water
rho_2d[sphere_mask] = rho_water
c_2d[sphere_mask]   = c_water
del sphere_mask

gc.collect()

# =====================================================================
# 4. DEFINE SOURCE PULSE & COMPUTE SPECTRUM
# =====================================================================

# Time vector (µs)
t_vec  = np.arange(0, T_total + dt, dt)
N_time = len(t_vec)

if source_type == "Gaussian-modulated":
    t_center = 2.0 / (f0 * bw)
    decay    = (t_vec - t_center) ** 2 / (2.0 * (0.3 / (f0 * bw)) ** 2)
    pulse_signal = -np.exp(-decay) * np.sin(2.0 * np.pi * f0 * t_vec)

elif source_type == "N-shape":
    sigma    = 1.0 / (2.0 * np.pi * f0)
    t_center = 5.0 * sigma
    pulse_signal = -(t_vec - t_center) * np.exp(
        -(t_vec - t_center) ** 2 / (2.0 * sigma ** 2)
    )
    pulse_signal /= np.max(np.abs(pulse_signal))
else:
    raise ValueError(f"Unknown source_type: '{source_type}'")

# Spectrum via FFT
freqs          = np.arange(N_time) * (1.0 / dt) / N_time   # frequency axis (MHz)
Pulse_Spectrum = np.fft.fft(pulse_signal)

# Filter: keep only frequencies with sufficient energy, within (0, f_grid_max]
spectral_threshold = freq_threshold * np.max(np.abs(Pulse_Spectrum))
active_indices = np.where(
    (freqs <= f_grid_max)
    & (freqs > 0)                              # skip DC
    & (np.abs(Pulse_Spectrum) > spectral_threshold)
)[0]
n_active = len(active_indices)

# =====================================================================
# 5. POINT SOURCE DEFINITION
# =====================================================================

# Source placed at the focal point of the spherical lens
source_Y_idx = max(0, PPW * round((ideal_source_real + shift_Y_real) / scale_factor) - 1)


print("\n" + "=" * 60)
print("2D TRANSDUCER TIME-DOMAIN SIMULATION")
print("=" * 60)
print(f"  Source type           : {source_type}")
print(f"  Center frequency      : {f0:.0f} MHz")
print(f"  Max grid frequency    : {f_grid_max:.0f} MHz")
print(f"  Time step (dt)        : {dt*1e3:.3f} ns")
print(f"  Total time            : {T_total:.1f} µs  ({N_time} samples)")
print(f"  Active frequencies    : {n_active}")
print(f"  Domain                : {N_y} × {N_z} px  (pixel = {pixel_size:.2f} µm)")
print(f"  Boundary width        : {boundary_width_pixels} px")
print(f"  Tukey window          : {use_tukey_window}  (α = {alpha_taper})")
print(f"  Convergence threshold : {threshold:.0e}")
print("-" * 60)

# =====================================================================
# 6. SOLVER LOOP (FOURIER SYNTHESIS) — MEMORY-EFFICIENT
# =====================================================================
#
# Instead of allocating the full (N_y, N_z, N_time), we store only the active frequency fields in a compact
# array of shape (N_y, N_z, n_active).
#
# Time-domain frames are reconstructed on-the-fly later using a partial
# inverse DFT:  frame(t) = Re[ sum_k  field_k * exp(2πi·idx_k·t/N) ]

# Expand 2D arrays to 3D  (N_y, N_z, 1)
rho_3d = rho_2d[:, :, np.newaxis]
c_3d   = c_2d[:, :, np.newaxis]
a_3d   = a_2d[:, :, np.newaxis]

# Compact storage: only active frequency fields
P_f_compact = np.zeros((N_y, N_z, n_active), dtype=np.complex64)

# Sensor signal: full spectrum
P_f_sensor = np.zeros(N_time, dtype=np.complex128)

total_solves = n_active
t_start = wall_clock()

print(f"\nStarting Solver Loop ({total_solves} frequency steps)...\n")

for k, idx in enumerate(active_indices):
    f_curr = freqs[idx]

    # --- Anti-Gibbs: Tukey cosine taper at the band edge ---------------
    tukey_weight = 1.0
    if use_tukey_window:
        f_taper_start = (1.0 - alpha_taper) * f_grid_max
        if f_curr >= f_taper_start:
            tukey_weight = 0.5 * (
                1.0 + np.cos(np.pi * (f_curr - f_taper_start)
                             / (f_grid_max - f_taper_start))
            )

    spectral_weight = Pulse_Spectrum[idx] * tukey_weight

    # Progress reporting
    if k % 5 == 0 or k == total_solves - 1:
        print(f"  [{k + 1:>{len(str(total_solves))}}/{total_solves}]  "
              f"f = {f_curr:7.2f} MHz   |S| = {np.abs(spectral_weight):.3e}")

    # Build a unit-amplitude pressure point source
    source_data = np.zeros((1, 1, 1, 1), dtype=np.complex64)
    source_data[0, 0, 0, 0] = 1.0
    source_position = (3, source_Y_idx, center_z, 0)   # (component=p, y, z, singleton)
    sources = [(source_data, source_position)]

    # Run the frequency-domain solver 
    u, iterations, residual_norm = simulate_acoustic(
        rho=rho_3d,
        c=c_3d,
        a=a_3d,
        sources=sources,
        frequency=f_curr,
        pixel_size=pixel_size,
        periodic=(False, False, True),
        use_gpu=use_gpu,
        boundary_width=boundary_width_pixels,
        threshold=threshold,
        display=False,
    )

    # Extract 2D pressure field (component 3 = pressure, squeezed from 3D)
    p_field = u[3, :, :]

    # Store spectrally weighted field in compact array
    P_f_compact[:, :, k] = (p_field * spectral_weight).astype(np.complex64)

    # Sensor: average pressure over the active element ring
    if np.any(sensor_mask):
        p_sensor_mean = np.mean(p_field[sensor_mask])
        P_f_sensor[idx] = p_sensor_mean * spectral_weight

    # Conjugate symmetry for sensor (tiny array, no memory concern)
    neg_idx = N_time - idx
    if 0 < neg_idx < N_time and neg_idx != idx:
        P_f_sensor[neg_idx] = np.conj(P_f_sensor[idx])

    # Free solver output to release GPU/CPU memory
    del u, p_field
    gc.collect()

elapsed = wall_clock() - t_start
print(f"\n  Solver loop completed in {elapsed:.2f} s")

# Free 3D material arrays (keep 2D for contour overlays)
del rho_3d, c_3d, a_3d
gc.collect()

# =====================================================================
# 7. RECONSTRUCT SENSOR SIGNAL (IFFT — tiny, done in full)
# =====================================================================
print("Reconstructing sensor signal via IFFT ...")
P_t_sensor = np.real(np.fft.ifft(P_f_sensor))           # shape: (N_time,)
del P_f_sensor

# Spatial axes (µm)
y_axis = np.arange(N_y) * pixel_size
z_axis = np.arange(N_z) * pixel_size

# =====================================================================
# 8. OUTPUT PATH & FILENAME SUFFIX
# =====================================================================
script_dir = os.path.dirname(os.path.abspath(__file__))

# Build descriptive filename suffix
src_str = "N" if source_type == "N-shape" else "G"
thresh_str = f"{freq_threshold:g}".replace(".", "p")
tol_str = f"{threshold:.0e}".upper().replace("-", "minus")
actual_f_max = round(np.max(freqs[active_indices]))
win_str = "window_true" if use_tukey_window else "window_false"

suffix = (f"Source_{src_str}_freq{round(f0)}_err{tol_str}_ppw{PPW}"
          f"_scale{scale_factor}_bound{boundaries_wl}"
          f"_fThresh{thresh_str}_fMax{actual_f_max}_{win_str}")

print(f"Output suffix: {suffix}")


# =====================================================================
# 9. HELPER: ON-THE-FLY TIME-DOMAIN FRAME RECONSTRUCTION
# =====================================================================
def reconstruct_frame(ti):
    """Reconstruct a single time-domain frame from compact frequency storage.

    Uses the partial inverse DFT formula:
        frame(y, z) = (2/N) * Re[ sum_k  P_f_compact[:,:,k] * exp(2πi·idx_k·ti/N) ]

    The factor of 2 accounts for conjugate symmetry (we only stored
    positive frequencies). The 1/N factor comes from the IDFT normalization.
    """
    # Phase factors for all active frequencies at this time index
    phases = np.exp(2j * np.pi * active_indices * ti / N_time)  # shape: (n_active,)
    # Weighted sum across frequencies  →  (N_y, N_z)
    frame = np.sum(
        P_f_compact * phases[np.newaxis, np.newaxis, :],
        axis=2,
    )
    # Factor of 2 for conjugate symmetry, 1/N_time for IDFT normalization
    return (2.0 / N_time) * frame.real


def reconstruct_frame_with_log_compression(ti, log_alpha, max_P):
    """Reconstruct + apply signed log compression for display."""
    frame = reconstruct_frame(ti)
    return np.sign(frame) * np.log10(1.0 + log_alpha * np.abs(frame) / max_P)


# =====================================================================
# 10. COMPUTE GLOBAL MAX FOR LOG COMPRESSION
# =====================================================================
print("Scanning for global pressure maximum ...")

# Sample a subset of time steps to find the approximate global maximum
# (checking every frame would be slow, but the max typically occurs
# within the first few transit times)
n_scan = min(200, N_time)
scan_indices = np.linspace(0, N_time - 1, n_scan, dtype=int)
max_P_global = 0.0

for ti in scan_indices:
    frame = reconstruct_frame(ti)
    frame_max = np.max(np.abs(frame))
    if frame_max > max_P_global:
        max_P_global = frame_max
    del frame

if max_P_global == 0:
    max_P_global = 1.0  # Safety fallback

log_alpha = 1000   # Compression factor
clim_val = np.log10(1.0 + log_alpha * 1.0)
clim = (-clim_val, clim_val)

print(f"  Global max pressure: {max_P_global:.3e}")
print(f"  Log compression α = {log_alpha}, clim = ±{clim_val:.3f}")

# =====================================================================
# 11. SYNCHRONIZED ANIMATION (2D Field + Sensor Signal)
# =====================================================================
print("Generating synchronized animation ...")

# Target ~200 frames
step_size = max(1, N_time // 200)
frame_indices_anim = list(range(0, N_time, step_size))
# Always include the final frame
if frame_indices_anim[-1] != N_time - 1:
    frame_indices_anim.append(N_time - 1)

# Reconstruct first frame for initialization
first_frame = reconstruct_frame_with_log_compression(0, log_alpha, max_P_global)

fig, (ax_2d, ax_1d) = plt.subplots(1, 2, figsize=(15, 6))
fig.patch.set_facecolor("white")

# --- Subplot 1: 2D Pressure Field ---
h_img = ax_2d.imshow(
    first_frame,
    extent=[z_axis[0], z_axis[-1], y_axis[-1], y_axis[0]],
    aspect="auto",
    cmap="jet",
    vmin=clim[0], vmax=clim[1],
    origin="upper",
)
ax_2d.invert_yaxis()
fig.colorbar(h_img, ax=ax_2d, fraction=0.046, pad=0.04)

# Material contour overlays
ax_2d.contour(z_axis, y_axis, rho_2d, levels=[2000], colors="k", linewidths=1)
ax_2d.contour(z_axis, y_axis, rho_2d, levels=[4300], colors="r", linewidths=1)

title_2d = ax_2d.set_title(f"2D Plane — Time: {t_vec[0]:.3f} µs", fontsize=13)
ax_2d.set_xlabel("z (Width) (µm)")
ax_2d.set_ylabel("y (Depth) (µm)")

del first_frame

# --- Subplot 2: Sensor Signal ---
y_min = np.min(P_t_sensor)
y_max = np.max(P_t_sensor)
y_margin = 0.1 * (y_max - y_min) if (y_max - y_min) > 0 else 1.0
y_lims = (y_min - y_margin, y_max + y_margin)

(h_line,) = ax_1d.plot(t_vec[0], P_t_sensor[0], "b-", linewidth=1.5)
ax_1d.set_xlim(0, t_vec[-1])
ax_1d.set_ylim(*y_lims)
title_1d = ax_1d.set_title(f"Sensor Signal — Time: {t_vec[0]:.3f} µs",
                            fontsize=13, fontweight="bold")
ax_1d.set_xlabel("Time (µs)", fontsize=12)
ax_1d.set_ylabel("Pressure (A.U.)", fontsize=12)
ax_1d.grid(True, alpha=0.3)

fig.tight_layout()


def _update(frame_num):
    ti = frame_indices_anim[frame_num]
    # Reconstruct this frame on the fly (no full array in memory)
    frame_data = reconstruct_frame_with_log_compression(ti, log_alpha, max_P_global)
    # Update 2D image
    h_img.set_data(frame_data)
    title_2d.set_text(f"2D Plane — Time: {t_vec[ti]:.3f} µs")
    # Update sensor trace (show history up to current time)
    h_line.set_xdata(t_vec[:ti + 1])
    h_line.set_ydata(P_t_sensor[:ti + 1])
    title_1d.set_text(f"Sensor Signal — Time: {t_vec[ti]:.3f} µs")
    return h_img, h_line, title_2d, title_1d


# Try MP4 first; fall back to GIF if ffmpeg not available
anim = FuncAnimation(
    fig, _update,
    frames=len(frame_indices_anim),
    interval=67, blit=True, repeat=True,
)

anim_path = os.path.join(script_dir, f"Sonaxis_Sync_Anim_{suffix}.mp4")
try:
    writer = FFMpegWriter(fps=15)
    print(f"  Saving animation → {anim_path}")
    anim.save(anim_path, writer=writer)
except Exception:
    anim_path = anim_path.replace(".mp4", ".gif")
    print(f"  ffmpeg not found, falling back to GIF → {anim_path}")
    anim.save(anim_path, writer="pillow", fps=15)

plt.close(fig)
print(f"  Animation saved → {anim_path}")

# =====================================================================
# 12. STATIC SENSOR SIGNAL PLOT
# =====================================================================
fig_sensor, ax_sensor = plt.subplots(figsize=(10, 5))
fig_sensor.patch.set_facecolor("white")
ax_sensor.plot(t_vec, P_t_sensor, "b-", linewidth=1.5)
ax_sensor.set_title("Averaged Pressure Signal on Active Element (2D)",
                     fontsize=16, fontweight="bold")
ax_sensor.set_xlabel("Time (µs)", fontsize=14)
ax_sensor.set_ylabel("Pressure (A.U.)", fontsize=14)
ax_sensor.grid(True, alpha=0.3)
ax_sensor.tick_params(labelsize=12)
fig_sensor.tight_layout()

sensor_path = os.path.join(script_dir, f"Simulated_Transducer_Signal_2D_{suffix}.png")
fig_sensor.savefig(sensor_path, dpi=150)
plt.close(fig_sensor)
print(f"  Sensor plot saved → {sensor_path}")

# =====================================================================
# 13. GEOMETRY VISUALIZATION
# =====================================================================
fig_geom, ax_geom = plt.subplots(figsize=(8, 6))
fig_geom.patch.set_facecolor("white")
im_geom = ax_geom.imshow(
    rho_2d,
    extent=[z_axis[0], z_axis[-1], y_axis[-1], y_axis[0]],
    aspect="auto",
    cmap="jet",
    origin="upper",
)
ax_geom.set_xlabel("z (Width) (µm)")
ax_geom.set_ylabel("y (Depth) (µm)")
ax_geom.set_title("Geometry — Density (kg/m³)", fontsize=14)
fig_geom.colorbar(im_geom, ax=ax_geom)
fig_geom.tight_layout()

geom_path = os.path.join(script_dir, f"Geometry_2D_{suffix}.png")
fig_geom.savefig(geom_path, dpi=150)
plt.close(fig_geom)
print(f"  Geometry plot saved → {geom_path}")

print("\nDone.")
