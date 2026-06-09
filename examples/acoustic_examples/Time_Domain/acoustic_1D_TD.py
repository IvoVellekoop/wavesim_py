"""
1D Acoustic Time-Domain Simulation via Fourier Synthesis

Reconstructs a broadband time-domain pressure field from repeated
frequency-domain solves using the wavesim acoustic solver.

Approach:
    1. Define a time-domain source pulse (Gaussian-modulated or N-shape).
    2. Decompose it into frequency components via FFT.
    3. Filter out weak frequencies and optionally apply a Tukey window
       to suppress Gibbs ringing at the band edge.
    4. For each active frequency, run the frequency-domain solver and
       weight the resulting pressure field by the spectral coefficient.
    5. Enforce conjugate symmetry so the IFFT output is real-valued.
    6. Reconstruct the full space–time pressure field via IFFT.

Outputs:
    - Propagation animation  →  propagation.gif  (same folder as this script)
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from time import time as wall_clock

from wavesim import simulate_acoustic

# =====================================================================
# 1. SIMULATION PARAMETERS
# =====================================================================

# --- Source Pulse ---
source_type = "Gaussian-modulated"   # Options: 'Gaussian-modulated', 'N-shape'
f0          = 1000.0                 # Center / peak frequency (Hz)
bw          = 1.0                    # Fractional bandwidth (Gaussian envelope width)
f_grid_max  = 4000.0                 # Maximum frequency to solve (Hz)

# --- Time Parameters ---
dt      = 1.0 / (4.0 * f_grid_max)  # Time step — Nyquist-safe for f_grid_max
T_total = 0.12                       # Total simulation time (seconds)

# --- Frequency Filtering ---
freq_threshold    = 0.05    # Include freqs whose |spectrum| > this fraction of peak
use_tukey_window  = False    # Apply Tukey (cosine-taper) window to suppress Gibbs ringing
alpha_taper       = 0.4     # Fraction of the band over which the taper rolls off

# --- Spatial Grid ---
pixel_size      = 0.1125     # meters 
domain_length   = 1.48 * 100  # meters 
boundary_width  = 4000        # pixels — absorbing boundary thickness

# --- Solver ---
threshold  = 1.0e-4
use_gpu    = True

# --- Material Properties (homogeneous water) ---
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
grid_shape = (Nx, 1, 1)

rho = np.empty(grid_shape, dtype=np.float32)
c   = np.empty(grid_shape, dtype=np.float32)
a   = np.empty(grid_shape,  dtype=np.float32)  
half = Nx // 2  
# First half 
rho[:half, :, :] = rho_water
c[:half, :, :]   = c_water
a[:half, :, :] = a_water

# Second half 
rho[half:, :, :] = rho_water
c[half:, :, :]   = c_water
a[half:, :, :] = a_water 


# =====================================================================
# 3. DEFINE SOURCE PULSE & COMPUTE SPECTRUM
# =====================================================================
t_vec  = np.arange(0, T_total + dt, dt)
N_time = len(t_vec)

if source_type == "Gaussian-modulated":
    # Gaussian-modulated sinusoidal burst (mimics a real transducer pulse)
    t_center = 2.0 / (f0 * bw)
    decay    = (t_vec - t_center) ** 2 / (2.0 * (0.3 / (f0 * bw)) ** 2)
    pulse_signal = -np.exp(-decay) * np.sin(2.0 * np.pi * f0 * t_vec)

elif source_type == "N-shape":
    # First derivative of a Gaussian — photoacoustic N-shaped pulse
    sigma    = 1.0 / (2.0 * np.pi * f0)
    t_center = 5.0 * sigma
    pulse_signal = -(t_vec - t_center) * np.exp(
        -(t_vec - t_center) ** 2 / (2.0 * sigma ** 2)
    )
    pulse_signal /= np.max(np.abs(pulse_signal))
else:
    raise ValueError(f"Unknown source_type: '{source_type}'")

# Spectrum via FFT
freqs          = np.arange(N_time) * (1.0 / dt) / N_time   # frequency axis (Hz)
Pulse_Spectrum = np.fft.fft(pulse_signal)

# Filter: keep only frequencies with sufficient energy, within [0, f_grid_max]
spectral_threshold = freq_threshold * np.max(np.abs(Pulse_Spectrum))
active_indices = np.where(
    (freqs <= f_grid_max)
    & (freqs > 0)                              # skip DC
    & (np.abs(Pulse_Spectrum) > spectral_threshold)
)[0]

print("\n" + "=" * 60)
print("1D ACOUSTIC TIME-DOMAIN SIMULATION — FOURIER SYNTHESIS")
print("=" * 60)
print(f"  Source type         : {source_type}")
print(f"  Center frequency    : {f0:.0f} Hz")
print(f"  Max grid frequency  : {f_grid_max:.0f} Hz")
print(f"  Time step (dt)      : {dt * 1e6:.1f} µs")
print(f"  Total time          : {T_total * 1e3:.1f} ms  ({N_time} samples)")
print(f"  Active frequencies  : {len(active_indices)}")
print(f"  Domain              : {Nx} px × {pixel_size} m = {domain_length:.1f} m")
print(f"  Boundary width      : {boundary_width} px")
print(f"  Tukey window        : {use_tukey_window}  (α = {alpha_taper})")
print("=" * 60)

# =====================================================================
# 4. SOLVER LOOP (FOURIER SYNTHESIS)
# =====================================================================
# Point source on the pressure component at the left edge of the domain
source_position = (3, 3, 0, 0)   # (component=p, x=3, y=0, z=0)

# Storage: pressure(x) at each DFT bin → will become time via IFFT
P_f_stack = np.zeros((Nx, N_time), dtype=np.complex128)

total_solves = len(active_indices)
t_start = wall_clock()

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
    if k % 10 == 0 or k == total_solves - 1:
        print(f"  [{k + 1:>{len(str(total_solves))}}/{total_solves}]  "
              f"f = {f_curr:7.1f} Hz   |S| = {np.abs(spectral_weight):.3e}")

    # Build a unit-amplitude point source for this frequency
    source_data = np.zeros((1, 1, 1, 1), dtype=np.complex64)
    source_data[0, 0, 0, 0] = 1.0
    sources = [(source_data, source_position)]

    # Run the frequency-domain solver
    u, iterations, residual_norm = simulate_acoustic(
        rho=rho,
        c=c,
        a=a,
        sources=sources,
        frequency=f_curr,
        pixel_size=pixel_size,
        periodic=(False, True, True),
        use_gpu=use_gpu,
        boundary_width=boundary_width,
        threshold=threshold,
        display = True,
    )

    # Extract 1D pressure field (component 3 after squeeze)
    p_field = u[3, :]

    # Accumulate the spectrally weighted field
    P_f_stack[:, idx] = p_field * spectral_weight

    # Conjugate symmetry ⇒ guarantees real-valued IFFT output
    neg_idx = N_time - idx
    if 0 < neg_idx < N_time and neg_idx != idx:
        P_f_stack[:, neg_idx] = np.conj(P_f_stack[:, idx])

elapsed = wall_clock() - t_start
print(f"\n  Solver loop completed in {elapsed:.2f} s")

# =====================================================================
# 5. RECONSTRUCT TIME DOMAIN (IFFT)
# =====================================================================
print("Reconstructing time-domain field via IFFT ...")
P_t = np.real(np.fft.ifft(P_f_stack, axis=1))   # shape: (Nx, N_time)

# Spatial axis
x = np.arange(Nx) * pixel_size



# =====================================================================
# 6. OUTPUT PATH
# =====================================================================
script_dir = os.path.dirname(os.path.abspath(__file__))
anim_path  = os.path.join(script_dir, "propagation.gif")

# =====================================================================
# 7. SAVE PROPAGATION ANIMATION AS GIF
# =====================================================================
# Subsample to ~200 frames 
frame_skip    = max(1, N_time // 200)
frame_indices = list(range(0, N_time, frame_skip))

fig_anim, ax_anim = plt.subplots(figsize=(12, 4))
(line,) = ax_anim.plot(x, P_t[:, 0], "b-", linewidth=1.2)
ax_anim.set_xlim(x[0], x[-1])

y_lim = max(np.max(np.abs(P_t)) * 1.1, 1e-30)
ax_anim.set_ylim(-y_lim, y_lim)
ax_anim.set_xlabel("Position (m)")
ax_anim.set_ylabel("Pressure (Pa)")
title_txt = ax_anim.set_title("t = 0.000 ms")
ax_anim.grid(True, alpha=0.3)
fig_anim.tight_layout()


def _update(frame_num):
    ti = frame_indices[frame_num]
    line.set_ydata(P_t[:, ti])
    title_txt.set_text(f"t = {t_vec[ti] * 1e3:.3f} ms")
    return line, title_txt


anim = FuncAnimation(
    fig_anim, _update,
    frames=len(frame_indices),
    interval=50, blit=True, repeat=True,
)

print(f"  Saving animation   →  {anim_path}  (this may take a moment ...)")  
anim.save(anim_path, writer="pillow", fps=20)
plt.close(fig_anim)
print(f"  Animation saved    →  {anim_path}")
print("\nDone.")
