# Live-display and progress callbacks for wavesim simulations


import numpy as np
import matplotlib.pyplot as plt


class DisplayCallback:
    """Live-updating matplotlib display callback for wavesim simulations.

    Works with all simulation domain types:
        Acoustic: displays Re(component) scaled to physical units
            (Pa for pressure, m/s for velocity).
        Maxwell: displays |E| (total electric field magnitude).
        Helmholtz: displays |E| (scalar field magnitude).

    The domain type is auto-detected from the domain argument on the
    first callback invocation.

    At each update step the callback:
        Optionally shows a log-scale convergence plot (residual vs iteration).
        Shows the appropriate field quantity for the detected domain type.

    Args:
        component (int):
            Which component of the state vector to display.
            Only used for Acoustic domains (0=vx, 1=vy, 2=vz, 3=p).
            Ignored for Maxwell (always |E|) and Helmholtz (scalar).
            Default: 3 (pressure).
        cross_section (float | None):
            For 3-D fields, selects a fractional position (0–1) along the
            first spatial axis that is not displayed, to obtain a 2-D
            slice for imshow. Set to None to use the centre plane.
            Default: 0.5 (mid-plane).
        update_interval (int):
            Redraw every update_interval iterations. Default: 50.
        pixel_size (float | None):
            Physical size of one pixel (same units as the simulation). If
            provided, axis ticks will be labelled in physical units. If
            None, axis ticks are in pixels. Default: None.
        show_convergence (bool):
            If True (default), a semilog convergence curve is plotted
            above the field panel.
        cmap (str | None):
            Matplotlib colourmap for 2-D image plots. If None
            (default), the colourmap is chosen automatically based on the
            domain type: 'RdBu_r' for Acoustic (diverging, centered
            on zero) and 'inferno' for Maxwell/Helmholtz (sequential).
        figsize (tuple[float, float]):
            Figure size passed to plt.figure. Default: (12, 5).
        vmax (float | None):
            Maximum value for the color scale (and y-axis for 1D). If None,
            it auto-scales to the global maximum. Manually setting this is
            recommended for point sources to avoid the singularity
            washing out the rest of the field. Default: None.
    """

    def __init__(
        self,
        *,
        component: int = 3,
        cross_section: float | None = 0.5,
        update_interval: int = 50,
        pixel_size: float | None = None,
        show_convergence: bool = True,
        cmap: str | None = None,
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

        # Cached domain mode (detected on first call)
        self._mode: str | None = None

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
            domain:         The simulation domain object (Acoustic, Maxwell,
                            or Helmholtz).
            iteration:      Current iteration number, or ``-1`` on final call.
            x:              Current solver state (internal-scale Array).
            residual_norm:  Relative residual norm squared.
            max_iterations: Maximum iterations configured for the run.
            threshold:      Convergence threshold configured for the run.

        Returns:
            True (always - to continue iterating).
        """
        # Auto-detect domain type on first call
        if self._mode is None:
            self._mode = self._detect_mode(domain)

        final_call = iteration == -1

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
            last_res = self._residuals[-1] if self._residuals else residual_norm
            status = "converged" if last_res < threshold else "stopped (max iterations)"
            print(f"\n[DisplayCallback] Simulation {status} — " f"iteration {last_iter}, residual = {last_res:.3e}")

        return True

    # ------------------------------------------------------------------
    #  Domain detection
    # ------------------------------------------------------------------

    def _detect_mode(self, domain) -> str:
        """Detect the simulation type from the domain object."""
        from wavesim.acousticdomain import Acoustic
        from wavesim.maxwelldomain import Maxwell
        from wavesim.helmholtzdomain import Helmholtz

        if isinstance(domain, Acoustic):
            return "acoustic"
        elif isinstance(domain, Maxwell):
            return "maxwell"
        elif isinstance(domain, Helmholtz):
            return "helmholtz"
        else:
            raise TypeError(
                f"Unsupported domain type: {type(domain).__name__}. "
                f"DisplayCallback supports Acoustic, Maxwell, and Helmholtz domains."
            )

    def _get_display_info(self) -> tuple[str, str, str, str]:
        """Return (field_label, unit, title_prefix, default_cmap) for the current mode."""
        if self._mode == "acoustic":
            cname = {0: "vx", 1: "vy", 2: "vz", 3: "p"}.get(self.component, "field")
            unit = "[Pa]" if self.component == 3 else "[m/s]"
            return f"Re({cname})", unit, "Acoustic solver", "RdBu_r"
        elif self._mode == "maxwell":
            return "|E|", "[V/m]", "Maxwell solver", "inferno"
        elif self._mode == "helmholtz":
            return "|E|", "[V/m]", "Helmholtz solver", "inferno"
        else:
            raise RuntimeError("DisplayCallback mode not set. This should not happen.")

    # ------------------------------------------------------------------
    #                           Rendering
    # ------------------------------------------------------------------

    def _render(self, *, field_slice: np.ndarray, coords, axis_label: str, threshold: float, iteration: int):
        """Render the simulation state to a matplotlib figure."""
        field_label, unit, title_prefix, default_cmap = self._get_display_info()
        cmap = self.cmap if self.cmap is not None else default_cmap
        signed = self._mode == "acoustic"

        # Reuse the existing figure window instead of destroying it.
        # This prevents flickering and window-stealing in interactive backends.
        fig = plt.figure(num="WaveSim Display", figsize=self.figsize, constrained_layout=True)
        fig.clf()  # Clear previous axes

        n_rows = 2 if self.show_convergence else 1
        # Create fresh axes on the existing figure
        axes = fig.subplots(n_rows, 1, squeeze=False)

        fig.suptitle(
            f"{title_prefix} — {field_label} — iteration {iteration}",
            fontweight="bold",
        )

        ax_field = axes[-1, 0]
        ax_conv = axes[0, 0] if self.show_convergence else None

        # --- convergence subplot ---
        if ax_conv is not None and self._iterations:
            ax_conv.semilogy(self._iterations, self._residuals, color="#2196F3", lw=1.5, label="residual")
            ax_conv.axhline(threshold, color="#F44336", ls="--", lw=1, label=f"threshold={threshold:.1e}")
            ax_conv.set_xlabel("Iteration")
            ax_conv.set_ylabel("Relative residual")
            ax_conv.set_title("Convergence")
            ax_conv.grid(True, which="both", alpha=0.4)
            ax_conv.legend(fontsize=8)

        # --- field subplot ---

        # Automatic scaling to handle point-source singularities:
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
            vmin = -vmax if signed else 0.0
            im = ax_field.imshow(
                field_slice.T,
                origin="lower",
                aspect="auto",
                cmap=cmap,
                vmin=vmin,
                vmax=vmax,
                extent=[cx[0], cx[-1], cy[0], cy[-1]],
            )
            cbar = fig.colorbar(im, ax=ax_field, fraction=0.03, pad=0.02)
            cbar.set_label(f"{field_label} {unit}")
            ax_field.set_xlabel("y" if self.pixel_size is None else "y [m]")
            ax_field.set_ylabel("z" if self.pixel_size is None else "z [m]")
        else:
            ax_field.plot(coords, field_slice, color="#E91E63", lw=1.5)
            if self.vmax is not None:
                if signed:
                    ax_field.set_ylim(-self.vmax, self.vmax)
                else:
                    ax_field.set_ylim(0, self.vmax)
            ax_field.set_xlabel(axis_label)
            ax_field.set_ylabel(f"{field_label} {unit}")
            ax_field.grid(True, alpha=0.4)
            if signed:
                ax_field.axhline(0, color="k", lw=0.5, alpha=0.4)

        ax_field.set_title(f"{field_label} (physical)")

        plt.pause(0.001)

    # ------------------------------------------------------------------
    # Field extraction
    # ------------------------------------------------------------------

    def _extract_slice(self, x, domain) -> tuple[np.ndarray, np.ndarray | None, str]:
        """Extract a 1-D or 2-D field slice from the solver state.

        For Acoustic domains, extracts Re(component) scaled to physical units.
        For Maxwell domains, computes |E| = sqrt(|Ex|² + |Ey|² + |Ez|²).
        For Helmholtz domains, computes |E| = abs(E).

        Returns:
            (field_slice, coords, axis_label)
        """
        state = np.asarray(x.gather() if hasattr(x, "gather") else x)

        if self._mode == "acoustic":
            field = self._extract_acoustic(state, domain)
        elif self._mode == "maxwell":
            field = self._extract_maxwell(state)
        elif self._mode == "helmholtz":
            field = self._extract_helmholtz(state)

        # Squeeze singleton spatial dimensions (e.g. 1-D simulations)
        field = field.squeeze()

        return self._cross_section(field)  # todo: also return coordinates and axis labels!

    def _extract_acoustic(self, state: np.ndarray, domain) -> np.ndarray:
        """Extract Re(component) in physical units for Acoustic domains.

        Applies the appropriate Tr un-scaling factor (tr_p for pressure,
        tr_v for velocity) so the displayed values are in physical units.
        """
        comp = min(self.component, state.shape[0] - 1)
        field = state[comp]
        tr = getattr(domain, "tr_p", 1.0) if comp == 3 else getattr(domain, "tr_v", 1.0)
        return np.real(field * tr)

    def _extract_maxwell(self, state: np.ndarray) -> np.ndarray:
        """Compute |E| = sqrt(|Ex|² + |Ey|² + |Ez|²) for Maxwell domains."""
        return np.sqrt(np.abs(state[0]) ** 2 + np.abs(state[1]) ** 2 + np.abs(state[2]) ** 2)

    def _extract_helmholtz(self, state: np.ndarray) -> np.ndarray:
        """Compute |E| = abs(E) for Helmholtz domains."""
        return np.abs(state)

    # ------------------------------------------------------------------
    # Cross-sectioning and coordinate helpers
    # ------------------------------------------------------------------

    def _cross_section(self, field: np.ndarray) -> tuple[np.ndarray, np.ndarray | tuple, str]:
        """Take a 1-D or 2-D cross-section from a squeezed spatial field."""
        if field.ndim == 1:
            coords = self._make_coords(field.shape[0])
            return field, coords, self._axis_label("x")

        if field.ndim == 2:
            cx = self._make_coords(field.shape[0])
            cy = self._make_coords(field.shape[1])
            return field, (cx, cy), "x / y"

        # 3-D: take a cross-section along the first axis
        if self.cross_section is not None:
            idx = int(np.clip(round(self.cross_section * (field.shape[0] - 1)), 0, field.shape[0] - 1))
            slice_2d = field[idx, :, :]
        else:
            slice_2d = field[field.shape[0] // 2, :, :]

        cy = self._make_coords(slice_2d.shape[0])
        cz = self._make_coords(slice_2d.shape[1])
        return slice_2d, (cy, cz), "y / z"

    def _make_coords(self, n: int) -> np.ndarray:
        coords = np.arange(n, dtype=float)
        if self.pixel_size is not None:
            coords = coords * self.pixel_size
        return coords

    def _axis_label(self, name: str) -> str:
        return f"{name} [m]" if self.pixel_size is not None else f"{name} [px]"
