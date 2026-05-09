
#Live-display and progress callbacks for simulate_acoustic


import numpy as np
import matplotlib.pyplot as plt



class AcousticDisplayCallback:
    """Live-updating matplotlib display callback for acoustic simulations.

    Mirrors the functionality of the MATLAB ``DisplayCallback`` class.

    At each update step the callback:
      * Optionally shows a log-scale convergence plot (residual vs iteration).
      * Shows Re(p) (real part of the selected component) scaled to physical
        units via the domain's Tr factor.

    Args:
        component (int):
            Which component of the 4-component state vector to display.
            0=vx, 1=vy, 2=vz, 3=p (pressure). Default: 3 (pressure).
        cross_section (float | None):
            For 3-D fields, selects a fractional position (0–1) along the
            *first* spatial axis that is **not** displayed, to obtain a 2-D
            slice for ``imshow``. Set to ``None`` to use the centre plane.
            Default: 0.5 (mid-plane).
        update_interval (int):
            Redraw every ``update_interval`` iterations. Default: 50.
        pixel_size (float | None):
            Physical size of one pixel (same units as the simulation). If
            provided, axis ticks will be labelled in physical units. If
            ``None``, axis ticks are in pixels. Default: None.
        show_convergence (bool):
            If ``True`` (default), a semilog convergence curve is plotted
            above the field panel.
        cmap (str):
            Matplotlib colourmap for 2-D image plots. Default: ``'RdBu_r'``
            (diverging, centred on zero — ideal for Re(p)).
        figsize (tuple[float, float]):
            Figure size passed to ``plt.figure``. Default: ``(12, 5)``.
        vmax (float | None):
            Maximum value for the color scale (and y-axis for 1D). If ``None``,
            it auto-scales to the global maximum. Manually setting this is
            highly recommended for point sources to avoid the singularity
            washing out the rest of the field. Default: ``None``.
    """

    def __init__(
        self,
        *,
        component: int = 3,
        cross_section: float | None = 0.5,
        update_interval: int = 50,
        pixel_size: float | None = None,
        show_convergence: bool = True,
        cmap: str = "RdBu_r",
        figsize: tuple[float, float] = (12, 5),
        vmax: float | None = None,
    ):
        self.component = component
        self.cross_section = cross_section
        self.update_interval = update_interval
        self.pixel_size = pixel_size
        self.show_convergence = show_convergence
        self.cmap = cmap
        self.figsize = figsize
        self.vmax = vmax

        # State accumulated across iterations
        self._residuals: list[float] = []
        self._iterations: list[int] = []

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def __call__(
        self,
        domain,
        iteration: int,
        x,
        *,
        residual_norm: float,
        max_iterations: int,
        threshold: float,
        **kwargs,
    ) -> bool:
        """Called by ``preconditioned_richardson`` after every iteration.

        Args:
            domain:         The ``Acoustic`` domain object.
            iteration:      Current iteration number, or ``-1`` on final call.
            x:              Current solver state (internal-scale Array).
            residual_norm:  Relative residual norm squared.
            max_iterations: Maximum iterations configured for the run.
            threshold:      Convergence threshold configured for the run.

        Returns:
            ``True`` (always – to continue iterating).
        """
        final_call = (iteration == -1)

        # Always record convergence data
        if not final_call:
            self._residuals.append(float(residual_norm))
            self._iterations.append(iteration)

        # Only redraw at the requested interval (or on the final call)
        if not final_call and (iteration % self.update_interval != 0):
            return True

        # Extract a numpy cross-section from the solver state
        field_slice, coords, axis_label = self._extract_slice(x, domain)

        # Render: clear previous inline output, then draw a fresh figure
        self._render(
            field_slice=field_slice,
            coords=coords,
            axis_label=axis_label,
            threshold=threshold,
            iteration=iteration if not final_call else (self._iterations[-1] if self._iterations else 0),
        )

        if final_call:
            last_iter = self._iterations[-1] if self._iterations else 0
            last_res  = self._residuals[-1] if self._residuals else residual_norm
            status = "converged" if last_res < threshold else "stopped (max iterations)"
            print(f"\n[AcousticDisplayCallback] Simulation {status} — "
                  f"iteration {last_iter}, residual = {last_res:.3e}")

        return True

    # ------------------------------------------------------------------
    #                           Rendering
    # ------------------------------------------------------------------

    def _render(self, *, field_slice: np.ndarray, coords, axis_label: str, threshold: float, iteration: int):
        """Render the simulation state to a matplotlib figure."""
        cname = {0: "vx", 1: "vy", 2: "vz", 3: "p"}.get(self.component, "field")
        unit  = "[Pa]" if self.component == 3 else "[m/s]"

        # Reuse the existing figure window instead of destroying it.
        # This prevents flickering and window-stealing in interactive backends.
        fig = plt.figure(num="AcousticDisplay", figsize=self.figsize, constrained_layout=True)
        fig.clf()  # Clear previous axes

        n_rows = 2 if self.show_convergence else 1
        # Create fresh axes on the existing figure
        axes = fig.subplots(n_rows, 1, squeeze=False)
        
        fig.suptitle(
            f"Acoustic solver — Re({cname}) — iteration {iteration}",
            fontweight="bold",
        )

        ax_field = axes[-1, 0]
        ax_conv  = axes[0, 0] if self.show_convergence else None

        # --- convergence subplot ---
        if ax_conv is not None and self._iterations:
            ax_conv.semilogy(self._iterations, self._residuals,
                             color="#2196F3", lw=1.5, label="residual")
            ax_conv.axhline(threshold, color="#F44336", ls="--", lw=1,
                            label=f"threshold={threshold:.1e}")
            ax_conv.set_xlabel("Iteration")
            ax_conv.set_ylabel("Relative residual")
            ax_conv.set_title("Convergence")
            ax_conv.grid(True, which="both", alpha=0.4)
            ax_conv.legend(fontsize=8)

        # --- field subplot ---
        
        # Robust automatic scaling to handle point-source singularities:
        # Ignore empty space and find the 99.5th percentile of the active wave.
        if self.vmax is not None:
            vmax = self.vmax
        else:
            abs_field = np.abs(field_slice)
            global_max = np.max(abs_field)
            if global_max > 0:
                active = abs_field[abs_field > 1e-6 * global_max]
                vmax = float(np.percentile(active, 99.5)) if active.size > 10 else global_max
            else:
                vmax = 1.0

        if field_slice.ndim == 2:
            cx, cy = coords
            im = ax_field.imshow(
                field_slice.T,
                origin="lower",
                aspect="auto",
                cmap=self.cmap,
                vmin=-vmax, vmax=vmax,
                extent=[cx[0], cx[-1], cy[0], cy[-1]],
            )
            cbar = fig.colorbar(im, ax=ax_field, fraction=0.03, pad=0.02)
            cbar.set_label(f"Re({cname}) {unit}")
            ax_field.set_xlabel("y" if self.pixel_size is None else "y [m]")
            ax_field.set_ylabel("z" if self.pixel_size is None else "z [m]")
        else:
            ax_field.plot(coords, field_slice, color="#E91E63", lw=1.5)
            if self.vmax is not None:
                ax_field.set_ylim(-self.vmax, self.vmax)
            ax_field.set_xlabel(axis_label)
            ax_field.set_ylabel(f"Re({cname}) {unit}")
            ax_field.grid(True, alpha=0.4)
            ax_field.axhline(0, color="k", lw=0.5, alpha=0.4)

        ax_field.set_title(f"Re({cname}) (physical)")

        plt.pause(0.001)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _extract_slice(self, x, domain) -> tuple[np.ndarray, np.ndarray | None, str]:
        """Extract a 1-D or 2-D real-part slice from the solver state.

        Applies the appropriate Tr un-scaling factor (tr_p for pressure,
        tr_v for velocity) so the displayed values are in physical units.

        Returns:
            (field_slice, coords, axis_label)
                field_slice: Re(component) in physical units — can be negative.
        """
        # x is a wavesim Array with shape (4, Nx, Ny, Nz)
        state = np.asarray(x.gather() if hasattr(x, "gather") else x)

        # Select the requested component
        comp   = min(self.component, state.shape[0] - 1)
        p_field = state[comp]  # shape: (Nx, Ny, Nz)

        # Un-scale from solver-internal to physical units
        tr = getattr(domain, "tr_p", 1.0) if comp == 3 else getattr(domain, "tr_v", 1.0)
        p_field = p_field * tr

        # Squeeze singleton spatial dimensions (e.g. 1-D simulations)
        p_field = p_field.squeeze()

        if p_field.ndim == 1:
            coords = self._make_coords(p_field.shape[0])
            return np.real(p_field), coords, self._axis_label("x")

        if p_field.ndim == 2:
            cx = self._make_coords(p_field.shape[0])
            cy = self._make_coords(p_field.shape[1])
            return np.real(p_field), (cx, cy), "x / y"

        # 3-D: take a cross-section along the first axis
        if self.cross_section is not None:
            idx = int(np.clip(
                round(self.cross_section * (p_field.shape[0] - 1)),
                0, p_field.shape[0] - 1
            ))
            p2d = p_field[idx, :, :]
        else:
            p2d = p_field[p_field.shape[0] // 2, :, :]

        cy = self._make_coords(p2d.shape[0])
        cz = self._make_coords(p2d.shape[1])
        return np.real(p2d), (cy, cz), "y / z"

    def _make_coords(self, n: int) -> np.ndarray:
        coords = np.arange(n, dtype=float)
        if self.pixel_size is not None:
            coords = coords * self.pixel_size
        return coords

    def _axis_label(self, name: str) -> str:
        return f"{name} [m]" if self.pixel_size is not None else f"{name} [px]"
