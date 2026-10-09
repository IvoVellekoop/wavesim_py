import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from time import time
import os

from wavesim import simulate_acoustic
from wavesim.utilities import acoustic_3d_sphere_analytical

def run_angle_tests():
    # -------------------- Simulation options -----------------
    PPW = 10
    pixel_size = 0.2 / PPW
    N = int(2.1 / pixel_size)
    if N % 2 == 0:
        N += 1
    frequency = 5000    # Hz
    threshold = 1e-6

    # -------------------- Domain & Medium --------------------
    Nx, Ny, Nz = N, N, N
    grid_shape = (Nx, Ny, Nz)

    rho_back = 1000.0
    c_back = 1000.0
    rho_sph = rho_back * 1.5
    c_sph = c_back * 1.5

    boundary_width = 5 * (c_back / frequency)

    rho = rho_back * np.ones(grid_shape, dtype=np.float32)
    c = c_back * np.ones(grid_shape, dtype=np.float32)
    a = np.zeros(grid_shape, dtype=np.float32)

    sphere_radius_idx = PPW * 2
    sphere_center_idx = np.array([Nx//2, Ny//2, Nz//2])

    X, Y, Z = np.mgrid[0:Nx, 0:Ny, 0:Nz]
    sphere_mask = ((X - sphere_center_idx[0])**2 +
                   (Y - sphere_center_idx[1])**2 +
                   (Z - sphere_center_idx[2])**2) <= sphere_radius_idx**2

    rho[sphere_mask] = rho_sph
    c[sphere_mask] = c_sph

    # -------------------- Source definition --------------------
    src_offset_idx = PPW * 5
    source_data = np.zeros((1, 1, 1, 1), dtype=np.complex64)
    source_data[0, 0, 0, 0] = 1.0

    source_position = (3, Nx//2, Ny//2 + src_offset_idx, Nz//2)
    sources = [(source_data, source_position)]

    # -------------------- Compute Analytical ONCE --------------------
    print('--- Computing Analytical Solution (Once) ---')
    x_vec = (np.arange(Nx) - Nx//2) * pixel_size
    y_vec = (np.arange(Ny) - Ny//2) * pixel_size
    Y_grid, X_grid = np.meshgrid(y_vec, x_vec)

    R_sphere_m = sphere_radius_idx * pixel_size
    R_source_m = src_offset_idx * pixel_size

    p_anal, p_inc, p_scat, p_int = acoustic_3d_sphere_analytical(
        X_grid=X_grid,
        Y_grid=Y_grid,
        frequency=frequency,
        c_background=c_back,
        rho_background=rho_back,
        c_sphere=c_sph,
        rho_sphere=rho_sph,
        R_sphere=R_sphere_m,
        source_y=R_source_m,
        n_terms=150,
    )
    mag_anal = np.abs(p_anal)
    print('Analytical solution computed.')
    
    # Pre-compute exclusions for plotting
    lam = c_back / frequency
    exclusion_radius = 1.0 * lam
    dist_from_src = np.sqrt(X_grid**2 + (Y_grid - R_source_m)**2)
    exclusion_mask = dist_from_src < exclusion_radius

    # -------------------- Run Tests -------------------------
    angles = np.arange(0, 95, 5)  # 0, 5, 10, ..., 45
    times = []
    iters = []

    print("\nStarting Angle Benchmark...")
    print(f"{'Angle (deg)':<15} {'Time (s)':<15} {'Iterations':<15}")
    print("-" * 45)

    out_dir = os.path.dirname(__file__)

    for angle in angles:
        start = time()
        u, iterations, residual_norm = simulate_acoustic(
            rho=rho,
            c=c,
            a=a,
            sources=sources,
            frequency=frequency,
            pixel_size=pixel_size,
            boundary_width=boundary_width,
            periodic=(False, False, False),
            use_gpu=True,
            threshold=threshold,
            display=False,
            display_update_interval=20,
            absorbing_type='pml-like-angle',
            tuning_angle_deg=float(angle)
        )
        elapsed = time() - start
        times.append(elapsed)
        iters.append(iterations)
        
        print(f"{angle:<15.1f} {elapsed:<15.2f} {iterations:<15}")

        # Extract Central Slice & Calibrate
        p_num_slice = u[3, :, :, Nz // 2]
        mag_num = np.abs(p_num_slice)
        
        calib_mask = Y_grid < -0.2
        scale_factor = np.mean(mag_anal[calib_mask]) / np.mean(mag_num[calib_mask])
        mag_num_scaled = mag_num * scale_factor
        
        # Prepare Plot Data
        plot_num = mag_num_scaled.copy()
        plot_num[exclusion_mask] = 0
        plot_anal = mag_anal.copy()
        plot_anal[exclusion_mask] = 0
        
        max_anal_val = np.max(mag_anal[~exclusion_mask])
        error_map = 100.0 * np.abs(mag_num_scaled - mag_anal) / max_anal_val
        error_map[exclusion_mask] = 0

        # Profiles
        mid_x_idx = Nx // 2
        offset_px = round(lam / pixel_size)
        
        valid_1d = (np.abs(y_vec - R_source_m) >= exclusion_radius) & (np.abs(y_vec) <= 1.0)
        y_prof = y_vec[valid_1d]
        
        prof_num_mid = mag_num_scaled[mid_x_idx, :][valid_1d]
        prof_anal_mid = mag_anal[mid_x_idx, :][valid_1d]
        prof_num_plus = mag_num_scaled[mid_x_idx + offset_px, :][valid_1d]
        prof_anal_plus = mag_anal[mid_x_idx + offset_px, :][valid_1d]
        prof_num_minus = mag_num_scaled[mid_x_idx - offset_px, :][valid_1d]
        prof_anal_minus = mag_anal[mid_x_idx - offset_px, :][valid_1d]
        
        # Plot
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        fig.suptitle(f'Validation - Angle: {angle} deg - {iterations} iters, {elapsed:.1f} s', fontsize=14, fontweight='bold')
        
        clim_range = (0, np.max(plot_anal))
        
        def draw_sphere(ax):
            ax.add_patch(Circle((0, 0), R_sphere_m, fill=False, edgecolor='k', linewidth=1))

        # (a)
        ax = axes[0, 0]
        im = ax.pcolormesh(y_vec, x_vec, plot_num, shading='auto', cmap='viridis', vmin=clim_range[0], vmax=clim_range[1])
        fig.colorbar(im, ax=ax)
        ax.set_aspect('equal')
        ax.set_title('Scaled Numerical')
        draw_sphere(ax)
        
        # (b)
        ax = axes[0, 1]
        im = ax.pcolormesh(y_vec, x_vec, plot_anal, shading='auto', cmap='viridis', vmin=clim_range[0], vmax=clim_range[1])
        fig.colorbar(im, ax=ax)
        ax.set_aspect('equal')
        ax.set_title('Analytical')
        draw_sphere(ax)
        
        # (c)
        ax = axes[0, 2]
        im = ax.pcolormesh(y_vec, x_vec, error_map, shading='auto', cmap='jet', vmin=0, vmax=10)
        fig.colorbar(im, ax=ax)
        ax.set_aspect('equal')
        ax.set_title('Relative Error (%)')
        draw_sphere(ax)
        
        # Profiles
        for idx, (ax, p_n, p_a, title) in enumerate(zip(
            axes[1, :], 
            [prof_num_mid, prof_num_plus, prof_num_minus], 
            [prof_anal_mid, prof_anal_plus, prof_anal_minus],
            ['Profile: Middle', 'Profile: +1λ', 'Profile: -1λ']
        )):
            ax.plot(y_prof, p_n, 'r-', linewidth=2, label='Numerical')
            ax.plot(y_prof, p_a, 'k--', linewidth=1.5, label='Analytical')
            ax.grid(True, alpha=0.3)
            ax.set_title(title)
            ax.legend(loc='upper left')
        
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"validation_angle_{int(angle)}.png"), dpi=100)
        print(f"Displaying validation plot for angle {angle}... (Close window to continue to next angle)")
        plt.show()

    # -------------------- Final Benchmark Plot -------------------------
    plt.figure(figsize=(10, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(angles, times, marker='o', linestyle='-', color='b', linewidth=2)
    plt.title("Simulation Time vs Tuning Angle")
    plt.xlabel("Tuning Angle (degrees)")
    plt.ylabel("Time (seconds)")
    plt.grid(True, linestyle='--', alpha=0.7)
    
    plt.subplot(1, 2, 2)
    plt.plot(angles, iters, marker='s', linestyle='-', color='r', linewidth=2)
    plt.title("Iterations to Converge vs Tuning Angle")
    plt.xlabel("Tuning Angle (degrees)")
    plt.ylabel("Iterations")
    plt.grid(True, linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    bench_path = os.path.join(out_dir, "benchmark_summary.png")
    plt.savefig(bench_path, dpi=150)
    plt.close()
    print(f"\nSaved all validation plots and benchmark summary to {out_dir}")

if __name__ == "__main__":
    run_angle_tests()
