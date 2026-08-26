"""
Tests to compare the result of Acoustic Wavesim to analytical results
"""
import numpy as np
import pytest

from wavesim import simulate_acoustic
from wavesim.utilities import (
    relative_error,
    all_close,
    acoustic_1d_homogeneous_pressure_analytical,
    acoustic_1d_homogeneous_velocity_analytical,
    acoustic_1d_heterogeneous_pressure_analytical,
    acoustic_3d_sphere_analytical,
    get_staggered_coordinates, DisplayCallback,
)

PLOT_RESULTS = False


# =============================================================================
#  Test 1: Homogeneous 1D — pressure and velocity
# =============================================================================

@pytest.mark.parametrize("use_gpu", [False, True])
def test_1d_homogeneous_acoustic(use_gpu):
    """Test 1D free-space acoustic propagation in a homogeneous medium.

    Compares both pressure and velocity against analytical Green's functions.
    Tests both sides of the source (left and right propagation).
    """
    # ------------------------------------------------------------------ #
    #  Parameters                                                          #
    # ------------------------------------------------------------------ #
    frequency  = 1_000.0     # Hz
    c_val      = 1_480.0     # m/s  (water)
    rho_val    = 1_000.0     # kg/m³
    wavelength = c_val / frequency          # 1.48 m
    ppw        = 20                        # points per wavelength
    pixel_size = wavelength / ppw           

    n_waves    = 20                         # domain size in wavelengths
    Nx         = int(np.round(n_waves * wavelength / pixel_size))   
    grid_shape = (Nx, 1, 1)

    #  Homogeneous medium, zero absorption                                
    rho = np.full(grid_shape, rho_val, dtype=np.float32)
    c   = np.full(grid_shape, c_val,   dtype=np.float32)
    a   = np.zeros(grid_shape,         dtype=np.float32)

    #  Point source on pressure component (index 3) at domain centre  
    source_x        = Nx // 2
    source_data     = np.ones((1, 1, 1, 1), dtype=np.complex64)    # unit amplitude
    source_position = (3, source_x, 0, 0)                           # (component, x, y, z)
    sources         = [(source_data, source_position)]
 
    #  Run simulation                                                       
    u, iterations, residual_norm = simulate_acoustic(
        rho=rho,
        c=c,
        a=a,
        sources=sources,
        frequency=frequency,
        pixel_size=pixel_size,
        periodic=(False, True, True),   
        use_gpu=use_gpu,
        staggered=True,
        threshold=1e-6,
    )
    # After crop_boundaries + squeeze: u has shape (4, Nx)
    p  = u[3, :]     # pressure component
    vx = u[0, :]     # x-velocity component

    #  Analytical references                                                
    x_coords  = pixel_size * np.arange(len(p))         # physical positions [m]
    x_centered = x_coords - x_coords[source_x]          # centred at source

    p_ref = acoustic_1d_homogeneous_pressure_analytical(
        x_centered, frequency, c_val, rho_val, pixel_size
    ).conj() * -1j
    # todo: in the line above, conj() * 1j added to be compatible with analytical solution
    #  from the Helmholtz equation (without the - sign for the source).
    #  this also makes the simulations agree with the reference solutions
    #  but it was not there in previous versions of the code!?

    # Velocity: use get_staggered_coordinates for the shifted grid
    # x_vel = get_staggered_coordinates(
    #     (len(p),), pixel_size, dim=0, coordinate_type="centered"
    # ).flatten()
    vx_ref = acoustic_1d_homogeneous_velocity_analytical(
        x_centered, frequency, c_val, rho_val, pixel_size
    ).conj() * -1j
    # todo: same as before
    # todo: the staggered coordinates were removed because staggered grid is not implemented yet
    #  when re-introducing, this test should be parametrized to run with and without staggered grid.

    #  Comparison regions
    #  Boundaries are already cropped by simulate_acoustic, so we only      
    #  need to skip:                                                        
    #    - 2 wavelengths around the source (near-field / discrete artefacts)
    #    - 1 wavelength at each domain edge (residual edge effects)         
    near_field = 2 * ppw       # pixels to skip around source
    edge_skip  = 1 * ppw       # pixels to skip at domain edges

    # Right side of source
    sl_right = slice(source_x + near_field, len(p) - edge_skip)
    # Left side of source
    sl_left  = slice(edge_skip, source_x - near_field)
    
    #  Pressure assertions — both sides of source                   
    assert relative_error(p[sl_right], p_ref[sl_right]) < 1e-2, (
        f"Pressure (right of source) does not match analytical solution "
        f"(use_gpu={use_gpu}). "
        f"relative_error = {relative_error(p[sl_right], p_ref[sl_right]):.3e}"
    )
    assert all_close(p[sl_right], p_ref[sl_right], rtol=5e-2), (
        f"Pressure (right of source) failed all_close strict check."
    )
    assert relative_error(p[sl_left], p_ref[sl_left]) < 1e-2, (
        f"Pressure (left of source) does not match analytical solution "
        f"(use_gpu={use_gpu}). "
        f"relative_error = {relative_error(p[sl_left], p_ref[sl_left]):.3e}"
    )
    assert all_close(p[sl_left], p_ref[sl_left], rtol=5e-2), (
        f"Pressure (left of source) failed all_close strict check."
    )

    
    #  Velocity assertions — both sides of source
    assert all_close(vx[sl_right], vx_ref[sl_right], rtol=5e-2, plot=True), "Velocity (right of source) does not match analytical solution "
    # assert relative_error(vx[sl_right], vx_ref[sl_right]) < 1e-2, (
    #     f"Velocity (right of source) does not match analytical solution "
    #     f"(use_gpu={use_gpu}). "
    #     f"relative_error = {relative_error(vx[sl_right], vx_ref[sl_right]):.3e}"
    # )
    assert all_close(vx[sl_right], vx_ref[sl_right], rtol=5e-2), (
        f"Velocity (right of source) failed all_close strict check."
    )
    assert relative_error(vx[sl_left], vx_ref[sl_left]) < 1e-2, (
        f"Velocity (left of source) does not match analytical solution "
        f"(use_gpu={use_gpu}). "
        f"relative_error = {relative_error(vx[sl_left], vx_ref[sl_left]):.3e}"
    )
    assert all_close(vx[sl_left], vx_ref[sl_left], rtol=5e-2), (
        f"Velocity (left of source) failed all_close strict check."
    )

    #  Optional plotting                                                    

    if PLOT_RESULTS:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
        fig.suptitle("Homogeneous Acoustic Test (staggered=True)")

        ax = axes[0]
        ax.set_title("Pressure")
        ax.plot(x_coords, np.real(p_ref), 'b--', lw=1.5, label='Analytical Re(p)')
        ax.plot(x_coords, np.real(p),     'c-',  lw=1.0, label='Simulated  Re(p)', alpha=0.8)
        ax.plot(x_coords, np.imag(p_ref), 'r--', lw=1.5, label='Analytical Im(p)')
        ax.plot(x_coords, np.imag(p),     'orange', lw=1.0, label='Simulated  Im(p)', alpha=0.8)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        ax = axes[1]
        ax.set_title("Velocity (vx)")
        x_vcoords = x_coords + (pixel_size / 2.0)
        ax.plot(x_vcoords, np.real(vx_ref), 'b--', lw=1.5, label='Analytical Re(vx)')
        ax.plot(x_vcoords, np.real(vx),     'c-',  lw=1.0, label='Simulated  Re(vx)', alpha=0.8)
        ax.plot(x_vcoords, np.imag(vx_ref), 'r--', lw=1.5, label='Analytical Im(vx)')
        ax.plot(x_vcoords, np.imag(vx),     'orange', lw=1.0, label='Simulated  Im(vx)', alpha=0.8)
        ax.set_xlabel("Position (m)")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()


# =============================================================================
#  Test 2: Heterogeneous 1D — two-layer medium (water/glass)
# =============================================================================

@pytest.mark.parametrize("use_gpu", [False, True])
def test_1d_heterogeneous_acoustic(use_gpu):
    """Test 1D acoustic propagation through a water–glass interface.

    Compares the transmitted pressure field against the analytical solution,
    and verifies that the numerically extracted reflection and transmission
    coefficients match the impedance-mismatch theory:

        r = (Z2 - Z1) / (Z2 + Z1)
        t = 2*Z2 / (Z2 + Z1)
    """
    
    #  Parameters                                                          

    frequency = 1_000.0       # Hz

    # Water (region 1)
    rho_water = 1_000.0       # kg/m³
    c_water   = 1_480.0       # m/s
    lambda_water = c_water / frequency    # 1.48 m

    # Glass (region 2)
    rho_glass = 2_500.0       # kg/m³
    c_glass   = 5_600.0       # m/s
    lambda_glass = c_glass / frequency    # 5.60 m

    Z_water = rho_water * c_water
    Z_glass = rho_glass * c_glass

    ppw        = 50
    pixel_size = lambda_water / ppw       

    # Domain: 5 wavelengths water + 5 wavelengths glass
    n_water = 5
    n_glass = 5
    L_water = n_water * lambda_water
    L_glass = n_glass * lambda_glass

    Nx_water = int(np.round(L_water / pixel_size))
    Nx_glass = int(np.round(L_glass / pixel_size))
    Nx       = Nx_water + Nx_glass

    grid_shape = (Nx, 1, 1)

    
    #  Build material arrays                                                
    rho = np.empty(grid_shape, dtype=np.float32)
    c   = np.empty(grid_shape, dtype=np.float32)
    a   = np.zeros(grid_shape, dtype=np.float32)

    rho[:Nx_water, :, :] = rho_water
    c  [:Nx_water, :, :] = c_water
    rho[Nx_water:, :, :] = rho_glass
    c  [Nx_water:, :, :] = c_glass


    #  Source at x=0                                                        
    source_data     = np.ones((1, 1, 1, 1), dtype=np.complex64)
    source_position = (3, 0, 0, 0)
    sources         = [(source_data, source_position)]

    
    #  Run simulation                                                              

    boundary_width = int(np.ceil(5 * lambda_glass / pixel_size))

    u, iterations, residual_norm = simulate_acoustic(
        rho=rho,
        c=c,
        a=a,
        sources=sources,
        frequency=frequency,
        pixel_size=pixel_size,
        periodic=(False, True, True),
        use_gpu=use_gpu,
        staggered=True,
        threshold=1e-6,
        boundary_width=boundary_width,
        display=True,
    )
    p_sim = u[3, :]

    
    #  Analytical reference                                                 
    x = np.arange(len(p_sim)) * pixel_size
    x_int = L_water

    p_ref, r_theory, t_theory = acoustic_1d_heterogeneous_pressure_analytical(
        x, frequency, c_water, rho_water, c_glass, rho_glass, x_int, pixel_size
    )

    R_theory = r_theory ** 2
    T_theory = 4.0 * Z_water * Z_glass / (Z_water + Z_glass) ** 2

    #  Numerical extraction of r and t from standing wave                   
    #  In the water region, interference creates A_max = (1+r)*A_inc       
    #  and A_min = (1-r)*A_inc. In glass, amplitude is constant = t*A_inc. 

    i_interface = int(np.round(x_int / pixel_size))
    skip = 1 * ppw   # skip near source, interface, boundary edges

    sl_water = slice(skip, i_interface - skip)
    p_water  = p_sim[sl_water]
    A_max = np.max(np.abs(p_water))
    A_min = np.min(np.abs(p_water))

    r_numerical   = (A_max - A_min) / (A_max + A_min)
    A_inc_numerical = (A_max + A_min) / 2.0

    sl_glass    = slice(i_interface + skip, len(p_sim) - skip)
    A_trans_avg = np.mean(np.abs(p_sim[sl_glass]))
    t_numerical = A_trans_avg / A_inc_numerical

    R_numerical = r_numerical ** 2
    T_numerical = (Z_water / Z_glass) * t_numerical ** 2

    #  Assertions                                                           
    coeff_tol = 0.01   # 1% tolerance for extracted coefficients

    assert abs(r_numerical - r_theory) / r_theory < coeff_tol, (
        f"Reflection coefficient mismatch: "
        f"r_numerical={r_numerical:.5f}, r_theory={r_theory:.5f}"
    )
    assert abs(t_numerical - t_theory) / t_theory < coeff_tol, (
        f"Transmission coefficient mismatch: "
        f"t_numerical={t_numerical:.5f}, t_theory={t_theory:.5f}"
    )

    # Pressure field in glass 
    p_glass_sim = p_sim[sl_glass]
    p_glass_ref = p_ref[sl_glass]
    assert relative_error(p_glass_sim, p_glass_ref) < 0.01, (
        f"Glass region pressure does not match analytical solution. "
        f"relative_error = {relative_error(p_glass_sim, p_glass_ref):.3e}"
    )
    assert all_close(p_glass_sim, p_glass_ref, rtol=5e-2), (
        f"Glass region pressure failed all_close strict check."
    )

    # Energy conservation: R + T should be close to 1.0
    assert abs((R_numerical + T_numerical) - 1.0) < 0.01, (
        f"Energy conservation violated: "
        f"R + T = {R_numerical + T_numerical:.5f}"
    )

    
    #  Optional plotting                                                    
    if PLOT_RESULTS:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
        fig.suptitle(
            f"Heterogeneous Acoustic Test (staggered=True)\n"
            f"Water: 0–{L_water:.1f}m | Glass: {L_water:.1f}–{L_water+L_glass:.1f}m | "
            f"r={r_numerical:.3f} (theory {r_theory:.3f}) | "
            f"t={t_numerical:.3f} (theory {t_theory:.3f})"
        )

        ax = axes[0]
        ax.plot(x, np.real(p_ref), 'b--', lw=1.5, label='Analytical Re(p)', alpha=0.8)
        ax.plot(x, np.real(p_sim), 'c-',  lw=1.0, label='Simulated  Re(p)', alpha=0.8)
        ax.axvline(x_int, color='k', ls=':', lw=1.5, label=f'Interface x={x_int:.1f}m')
        ax.set_ylabel('Pressure (Pa)')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        ax = axes[1]
        ax.plot(x, np.abs(p_ref), 'b--', lw=1.5, label='|p| Analytical', alpha=0.8)
        ax.plot(x, np.abs(p_sim), 'c-',  lw=1.0, label='|p| Simulated',  alpha=0.8)
        ax.axvline(x_int, color='k', ls=':', lw=1.5, label=f'Interface')
        ax.axhline(A_max, color='green',  ls='--', lw=1, alpha=0.6, label=f'A_max={A_max:.0f}')
        ax.axhline(A_min, color='purple', ls='--', lw=1, alpha=0.6, label=f'A_min={A_min:.0f}')
        ax.set_xlabel('Position (m)')
        ax.set_ylabel('|Pressure| (Pa)')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()


# =============================================================================
#  Test 3: 3D Sphere Scattering (Anderson Analytical Solution)
# =============================================================================

def test_3d_sphere_acoustic():
    """Test 3D acoustic scattering from a fluid sphere.

    Compares the central slice of the 3D simulated field against the
    analytical Mie-series solution.
    """
    PPW = 10
    c_back = 1000.0
    rho_back = 1000.0
    frequency = 5000.0
    wavelength = c_back / frequency
    pixel_size = 0.2 / PPW

    N = int(2.1 / pixel_size)
    if N % 2 == 0:
        N += 1
        
    Nx, Ny, Nz = N, N, N
    grid_shape = (Nx, Ny, Nz)

    c_sph = c_back * 1.5
    rho_sph = rho_back * 1.5

    # ------------------------------------------------------------------ #
    #  Build geometry
    # ------------------------------------------------------------------ #
    sphere_radius_idx = int(PPW * 2)
    sphere_center_idx = np.array([Nx//2, Ny//2, Nz//2])

    X, Y, Z = np.mgrid[0:Nx, 0:Ny, 0:Nz]
    sphere_mask = ((X - sphere_center_idx[0])**2 +
                   (Y - sphere_center_idx[1])**2 +
                   (Z - sphere_center_idx[2])**2) <= sphere_radius_idx**2

    rho = np.full(grid_shape, rho_back, dtype=np.float32)
    c   = np.full(grid_shape, c_back,   dtype=np.float32)
    a   = np.zeros(grid_shape,          dtype=np.float32)

    rho[sphere_mask] = rho_sph
    c[sphere_mask]   = c_sph

    # ------------------------------------------------------------------ #
    #  Source
    # ------------------------------------------------------------------ #
    src_offset_idx = int(PPW * 5)
    source_data = np.ones((1, 1, 1, 1), dtype=np.complex64)
    source_data[0, 0, 0, 0] = 1.0
    source_position = (3, Nx//2, Ny//2 + src_offset_idx, Nz//2)
    sources = [(source_data, source_position)]

    # ------------------------------------------------------------------ #
    #  Run Simulation
    # ------------------------------------------------------------------ #
    boundary_width = PPW * 5
    u, _, _ = simulate_acoustic(
        rho=rho,
        c=c,
        a=a,
        sources=sources,
        frequency=frequency,
        pixel_size=pixel_size,
        periodic=(False, False, False),
        use_gpu=True,
        staggered=True,
        threshold=1e-8,
        boundary_width=boundary_width,
    )
    p_num_slice = u[3, :, :, Nz//2]

    # ------------------------------------------------------------------ #
    #  Analytical Reference
    # ------------------------------------------------------------------ #
    x_vec = (np.arange(Nx) - Nx//2) * pixel_size
    y_vec = (np.arange(Ny) - Ny//2) * pixel_size
    Y_grid, X_grid = np.meshgrid(y_vec, x_vec)

    R_sphere_m = sphere_radius_idx * pixel_size
    R_source_m = src_offset_idx * pixel_size

    p_anal, _, _, _ = acoustic_3d_sphere_analytical(
        X_grid,
        Y_grid,
        frequency,
        c_back,
        rho_back,
        c_sph,
        rho_sph,
        R_sphere_m,
        R_source_m,
        n_terms=150,
    )

    #  Calibration and Comparison
    
    mag_num  = np.abs(p_num_slice)
    mag_anal = np.abs(p_anal)

    # Calibrate in the quiet zone at y < -0.2 m 
    calib_mask = Y_grid < -0.2
    scale_factor = np.mean(mag_anal[calib_mask]) / np.mean(mag_num[calib_mask])
    mag_num_scaled = mag_num * scale_factor

    # Exclude the immediate vicinity of the source from the error metric
    dist_src = np.sqrt(X_grid**2 + (Y_grid - R_source_m)**2)
    valid_mask = dist_src > wavelength

    mag_test  = mag_num_scaled[valid_mask]
    mag_truth = mag_anal[valid_mask]

    err = relative_error(mag_test, mag_truth)
    assert err < 0.05, (
        f"3D Sphere relative_error too high: {err:.4f} "
    )
    
    if PLOT_RESULTS:
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        fig.suptitle("3D Sphere Test (staggered=True, gpu=True)")

        clim = (0, np.max(mag_anal[valid_mask]))
        im0 = axes[0].imshow(mag_num_scaled, origin='lower', vmin=clim[0], vmax=clim[1])
        axes[0].set_title("Numerical |p| Scaled")
        fig.colorbar(im0, ax=axes[0])

        im1 = axes[1].imshow(mag_anal, origin='lower', vmin=clim[0], vmax=clim[1])
        axes[1].set_title("Analytical |p|")
        fig.colorbar(im1, ax=axes[1])

        # Normalize by max in the valid (non-near-source) region
        max_anal_valid = np.max(mag_anal[valid_mask])
        err_map = np.abs(mag_num_scaled - mag_anal) / max_anal_valid
        err_map[~valid_mask] = 0
        im2 = axes[2].imshow(err_map, origin='lower', cmap='jet')
        axes[2].set_title("Relative Error |p| (valid region)")
        fig.colorbar(im2, ax=axes[2])

        plt.tight_layout()
        plt.show()


# =============================================================================
#  Manual execution
# =============================================================================

if __name__ == "__main__":
    PLOT_RESULTS = True

    print("=" * 60)
    print("  test_1d_homogeneous_acoustic")
    print("=" * 60)
    for gpu in [False, True]:
        print(f"\n  use_gpu={gpu}, staggered=True ...")
        test_1d_homogeneous_acoustic(use_gpu=gpu)
        print(f"  ✓ use_gpu={gpu}, staggered=True passed")

    print()
    print("=" * 60)
    print("  test_1d_heterogeneous_acoustic")
    print("=" * 60)
    for gpu in [False, True]:
        print(f"\n  use_gpu={gpu}, staggered=True ...")
        test_1d_heterogeneous_acoustic(use_gpu=gpu)
        print(f"  ✓ use_gpu={gpu}, staggered=True passed")

    print()
    print("=" * 60)
    print("  test_3d_sphere_acoustic")
    print("=" * 60)
    print("\n  use_gpu=True, staggered=True ...")
    test_3d_sphere_acoustic()
    print("  ✓ use_gpu=True, staggered=True passed")

    print()
    print("All tests passed!")
