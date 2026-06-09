"""
Gibbs Ringing Test for acoustic_1D_TD.py

Visualises how the choice of f_grid_max and spectral windowing affect the
reconstructed time-domain pulse **before running any expensive solver**.

For each f_grid_max in a user-defined sweep:
  - Left panel : brick-wall (hard) cutoff  →  shows Gibbs ringing artefacts
  - Right panel: Tukey cosine-taper window  →  shows smooth pulse restoration

This lets you pick the right f_grid_max and alpha_taper values to feed into
acoustic_1D_TD.py without wasting compute.

Outputs:
    - gibbs_test.png   (saved in the same folder as this script)

Parameters are matched to acoustic_1D_TD.py defaults (Hz / seconds).
"""

import os
import numpy as np
import matplotlib.pyplot as plt

# =====================================================================
# 1. USER SETTINGS — adjust these to explore your parameter space
# =====================================================================

# --- Pulse (must match acoustic_1D_TD.py) ---
source_type = "Gaussian-modulated"   # Options: 'Gaussian-modulated', 'N-shape'
f0  = 1000.0      # Center frequency (Hz)   — same as acoustic_1D_TD.py
bw  = 1.0         # Fractional bandwidth     — same as acoustic_1D_TD.py

# --- f_grid_max sweep ---
f_max_start = 2000.0     # Starting f_grid_max (Hz)
f_max_end   = 4000.0     # Ending   f_grid_max (Hz)
f_step      = 1000.0     # Step size (Hz)

# --- Spectral filtering ---
freq_threshold = 0.05    # Same as acoustic_1D_TD.py
alpha_taper    = 0.4     # Cosine taper fraction for the Tukey window

# --- Time grid ---
# T_total must be long enough that the pulse fits; dt is set by the
# *highest* f_max in the sweep so that all reconstructions share the
# same time vector (critical for a fair overlay comparison).
T_total   = 0.1        # seconds — same as acoustic_1D_TD.py
dt        = 1.0 / (10.0 * f_max_end)   # oversampled for visual clarity
zoom_time = min(0.006, T_total)         # seconds — x-axis limit for zoomed view

# =====================================================================
# 2. BUILD TIME VECTOR & DEFINE IDEAL PULSE
# =====================================================================
t = np.arange(0, T_total + dt, dt)
N_time = len(t)

# Frequency axis (one-sided, same convention as acoustic_1D_TD.py)
freqs = np.arange(N_time) * (1.0 / dt) / N_time

if source_type == "Gaussian-modulated":
    t_center = 2.0 / (f0 * bw)
    decay    = (t - t_center) ** 2 / (2.0 * (0.3 / (f0 * bw)) ** 2)
    pulse_signal = -np.exp(-decay) * np.sin(2.0 * np.pi * f0 * t)

elif source_type == "N-shape":
    sigma    = 1.0 / (2.0 * np.pi * f0)
    t_center = 5.0 * sigma
    pulse_signal = -(t - t_center) * np.exp(
        -(t - t_center) ** 2 / (2.0 * sigma ** 2)
    )
    pulse_signal /= np.max(np.abs(pulse_signal))
else:
    raise ValueError(f"Unknown source_type: '{source_type}'")

# Full spectrum of the ideal pulse
Pulse_Spectrum = np.fft.fft(pulse_signal)
threshold = freq_threshold * np.max(np.abs(Pulse_Spectrum))

# =====================================================================
# 3. SETUP FIGURE — side-by-side comparison
# =====================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6), sharey=True)

# Plot the ideal (infinite-bandwidth) pulse on both panels
for ax in (ax1, ax2):
    ax.plot(t * 1e3, pulse_signal, "k-", linewidth=2.5,
            label="Ideal pulse")

ax1.set_title("No Window  (Brick-Wall Cutoff)\nGibbs Ringing", fontsize=13, fontweight="bold")
ax2.set_title(f"With Tukey Window  (α = {alpha_taper})\nSmooth Restoration", fontsize=13, fontweight="bold")

for ax in (ax1, ax2):
    ax.set_xlabel("Time (ms)", fontsize=12)
ax1.set_ylabel("Amplitude (a.u.)", fontsize=12)

# =====================================================================
# 4. MAIN LOOP — sweep f_grid_max values
# =====================================================================
f_max_values = np.arange(f_max_start, f_max_end + f_step / 2, f_step)
num_steps    = len(f_max_values)
cmap         = plt.cm.tab10
colors       = [cmap(i / max(num_steps - 1, 1)) for i in range(num_steps)]

print(f"\n--- Gibbs Ringing Test ---")
print(f"  Source         : {source_type}  (f₀ = {f0:.0f} Hz)")
print(f"  f_max sweep    : {f_max_start:.0f} → {f_max_end:.0f} Hz  "
      f"(step {f_step:.0f} Hz, {num_steps} values)")
print(f"  Tukey α        : {alpha_taper}")
print(f"  Time samples   : {N_time}  (dt = {dt*1e6:.1f} µs)")

for i, current_f_max in enumerate(f_max_values):
    # Active frequency bins for this cutoff
    active = np.where(
        (freqs <= current_f_max) & (np.abs(Pulse_Spectrum) > threshold)
    )[0]
    active_freqs = freqs[active]

    # ---- BRICK-WALL (no window) ----
    Filtered = np.zeros_like(Pulse_Spectrum)
    Filtered[active] = Pulse_Spectrum[active]

    # ---- TUKEY WINDOWED ----
    Tukey = np.zeros_like(Pulse_Spectrum)
    weights = np.ones(len(active))
    f_taper_start = (1.0 - alpha_taper) * current_f_max
    taper_mask = active_freqs >= f_taper_start
    weights[taper_mask] = 0.5 * (
        1.0 + np.cos(np.pi * (active_freqs[taper_mask] - f_taper_start)
                     / (current_f_max - f_taper_start))
    )
    Tukey[active] = Pulse_Spectrum[active] * weights

    # ---- CONJUGATE SYMMETRY for real IFFT ----
    neg_idx = N_time - active
    valid   = (neg_idx > 0) & (neg_idx < N_time) & (neg_idx != active)
    Filtered[neg_idx[valid]] = np.conj(Filtered[active[valid]])
    Tukey[neg_idx[valid]]    = np.conj(Tukey[active[valid]])

    # ---- RECONSTRUCT ----
    standard_pulse = np.real(np.fft.ifft(Filtered))
    tukey_pulse    = np.real(np.fft.ifft(Tukey))

    # ---- PLOT ----
    style = "--o" if i == num_steps - 1 else "--"
    markevery = max(1, N_time // 30) if i == num_steps - 1 else None
    label = f"f_max = {current_f_max:.0f} Hz"

    ax1.plot(t * 1e3, standard_pulse, style, color=colors[i],
             linewidth=1.5, markersize=3, markevery=markevery, label=label)
    ax2.plot(t * 1e3, tukey_pulse,    style, color=colors[i],
             linewidth=1.5, markersize=3, markevery=markevery, label=label)

    print(f"  [{i+1}/{num_steps}]  f_max = {current_f_max:7.0f} Hz  →  "
          f"{len(active)} active bins")

# =====================================================================
# 5. POLISH & SAVE
# =====================================================================
for ax in (ax1, ax2):
    ax.set_xlim(0, zoom_time * 1e3)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=9)

fig.suptitle(f"Gibbs Ringing Test  —  {source_type} pulse,  f₀ = {f0:.0f} Hz",
             fontsize=14, fontweight="bold", y=1.01)
fig.tight_layout()

script_dir = os.path.dirname(os.path.abspath(__file__))
out_path   = os.path.join(script_dir, "gibbs_test.png")
fig.savefig(out_path, dpi=150, bbox_inches="tight")
plt.close(fig)

print(f"\n  Figure saved  →  {out_path}")
print("Done.\n")
