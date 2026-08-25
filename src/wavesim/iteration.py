from typing import Callable, Optional

from wavesim.engine import Array
from wavesim.domain import Domain
import numpy as np

"""Various functions to evaluate (preconditioned) operators

Note: three types of units are used!
- physical source units: the unit of Ax=y in the original equation.
- physical field units: the unit of x in the original equation
- scaled units: dimensionless, used during the iteration.

Conversion from physical source units to scaled units: s = pre·y
Conversion from scaled units to physical field units: x = post·s
"""


def preconditioned_richardson(
    domain: Domain,
    source: Array,
    /,
    *,
    alpha: float = 0.75,
    max_iterations: int = 1000,
    threshold: float = 1.0e-6,
    full_residuals: bool = False,
    callback: Optional[Callable] = None,
    **kwargs,
):
    """
    WaveSim algorithm

    Args:
        domain (Domain): Helmholtz base parameters
        source (Array): source field
        alpha (float): relaxation parameter for the Richardson iteration
        max_iterations (int): maximum number of iterations
        threshold (float): threshold for the residual norm
        full_residuals (bool): when True, returns list of residuals for all iterations. Otherwise, returns final residual
        callback (Callable): callback function that is called after each iteration.
            The callback function should accept the following arguments:
            - The domain
            - The iteration number. At the end of the iteration, will be called with -1
            - The current field
            - Keyword only arguments:
                - tmp: A temporary array that can be used by the callback
                - residual_norm: The relative residual norm squared
                - max_iterations: the maximum number of iterations
                - threshold: the threshold for the residual norm squared
                - anything passed in **kwargs
            The callback function should return a boolean value:
            - True: Continue the iteration.
            - False: Stop the iteration.

    Returns:
        tuple: u, iteration count, residuals
    """
    if max_iterations <= 0:
        raise ValueError("max_iterations must be positive")

    # Reset the field u to zero
    x = domain.allocate(0.0)
    tmp = domain.allocate(None)
    callback_kwargs = dict(
        kwargs,
        tmp=tmp,
        max_iterations=max_iterations,
        threshold=threshold,
    )

    # compute initial residual norm (with preconditioned source) for normalization
    source_norm = source.norm_squared()  # |y|²
    if np.isnan(source_norm) or np.isclose(source_norm, 0.0):
        raise ValueError(f"Error, the norm of the source is {np.sqrt(source_norm)}.")
    preconditioner(domain, source, out=tmp)  # tmp = B(L+1)⁻¹y
    init_norm = tmp.norm_squared()  # |tmp|²
    if np.isnan(init_norm) or np.isclose(init_norm, 0.0):
        raise Exception(f"Internal error, the norm^2 of the preconditioned source is {init_norm}.")

    # save list of residuals
    residuals = []

    for i in range(max_iterations):
        # x = x + α Γ⁻¹ (y - A x)
        # normalize residual norm with preconditioned source (i.e., with norm of B(L+1)⁻¹y)
        residual_norm = (
            preconditioned_iteration(domain, x, source=source, out=x, tmp=tmp, alpha=alpha, compute_norm2=True)
            / init_norm
        )

        # callback
        if callback:  # todo: not tested
            continue_loop = callback(domain, i + 1, x, residual_norm=residual_norm, **callback_kwargs)
            if not continue_loop:
                break

        residuals.append(residual_norm)
        if residual_norm < threshold:
            break

    if callback:
        callback(domain, -1, x, residual_norm=residual_norm, **callback_kwargs)  # todo: not tested

    x.scale(domain.post_scale, out=x)

    # return u and u_iter cropped to roi, residual arrays, and state object with information on run
    return x.gather(), i + 1, residuals if full_residuals else residual_norm


def preconditioned_iteration(
    domain, x: Array, *, source: Array, out: Array, tmp: Array, alpha=0.75, compute_norm2=False
) -> float:
    """Run one preconditioned iteration.

    Vectors `x` and `out` are in **scaled units**, meaning that they need to be multiplied by post_scale
    to convert to the final solution in physical output units.
    Source term `y` is specified in **physical input units**, which need to be multiplied by pre_scale to convert to scaled units..

    Args:
        domain: Domain object
        x: input vector in scaled space
        out: output array that will receive the result, may be equal to x
        source: slot holding the source term
        tmp: slot for temporary storage, will be overwritten. Cannot be equal to x, may be equal to slot_out
        alpha: relaxation parameter for the Richardson iteration
        compute_norm2: when True, returns the squared norm of the residual. Otherwise, returns 0.0

    Richardson iteration:
        x -> x + α (y - A x)

    Preconditioned Richardson iteration:
    (note that x is in scaled space and thus needs to be multiplied by scale_post before applying A)
    (note: A = pre⁻¹ [L+V] post⁻¹ and Γ⁻¹=B(L+1)⁻¹ pre)
        x -> x + α Γ⁻¹ (y - A post x)
            = x + α [B (L+1)⁻¹ pre] (y - A post x)
            = x + α B (L+1)⁻¹ pre (y - pre⁻¹ [L+V] x)
            = x + α B (L+1)⁻¹ (pre y - [L+V] x)
            = x + α B (L+1)⁻¹ (pre y +  [1-V] x - [L+1] x)
            = x + α B [(L+1)⁻¹ (pre y + B x) - x]
            = x - α B x + α B (L+1)⁻¹ (pre y + B x)
    """
    if tmp is x:
        raise ValueError("x and slot_tmp should be different")

    medium, propagator = domain.medium, domain.propagator

    medium(x, out=tmp)  # [tmp] = B·x
    source.scale(domain.source_scale, offset=tmp, out=tmp)  # [tmp] = B·x + pre·y #todo: sign???
    propagator(tmp, out=tmp)  # [tmp] = (L+1)⁻¹ (B·x + pre·y)
    tmp.subtract(x, out=tmp)  # [tmp] = -x + (L+1)⁻¹ (B·x + pre·y)
    medium(tmp, out=tmp)  # [tmp] = -Bx + B(L+1)⁻¹ (B·x + pre·y))

    # optionally compute norm of residual of preconditioned system
    retval = tmp.norm_squared() if compute_norm2 else 0.0

    tmp.scale(alpha, offset=x, out=out)  # [out] = x - α B x + α B (L+1)⁻¹ (B·x + c·y)
    return retval


def forward(domain: Domain, x: Array, *, out: Array):
    """Evaluates the forward operator A= pre⁻¹ (L + V) post⁻¹

    `x` and `out` are in physical field and source units, respectively

    Args:
        domain: Domain object
        x: Input in field units.This array *will be overwritten* and must not be sparse!
        out: output in source units.
    """
    if x is out:
        raise ValueError("input and output must be different")

    x.divide(domain.post_scale, out=x)
    domain.medium(x, out=out)  # (1-V) x
    domain.inverse_propagator(x, out=x)  # (L+1) x
    x.subtract(out, out=out)  # (L+1) x - (1-V) x = -[L+V] x
    out.divide(domain.pre_scale, out=out)  # c⁻¹ (L+V) x


def preconditioned_operator(domain: Domain, x: Array, *, out: Array):
    """Evaluates the preconditioned operator (Γ⁻¹ A post) x

    Here, A = pre⁻¹ (L+V) post⁻¹
    Γ⁻¹ = B (L+1)⁻¹ pre is the left preconditioner,
    and post is the right preconditioner.

    Input `x` and output `out` are both in scaled units (needs to be multiplied by `domain.post_scale` to get the physical units).

    Then:

        Γ⁻¹ A post    = B (L+1)⁻¹ (L+V)
                            = B (L+1)⁻¹ (L+V)
                            = B (L+1)⁻¹ (L+V)
                            = B (L+1)⁻¹ ([L+1] - [1-V])
                            = (B - B (L+1)⁻¹ B)

    Args:
        domain: Domain object
        x: input in scaled units. *This slot will be overwritten!*
        out: output in scaled units.
    """
    if x is out:
        raise ValueError("x and slot_out must be different")

    domain.medium(x, out=x)  # B post⁻¹ x
    domain.propagator(x, out=out)  # (L+1)⁻¹ B post⁻¹ x
    domain.medium(out, out=out)  # B (L+1)⁻¹ B post⁻¹ x
    x.subtract(out, out=out)  # B - B (L+1)⁻¹ B x


def preconditioner(domain: Domain, y: Array, *, out: Array):
    """Evaluates Γ⁻¹ = B(L+1)⁻¹ pre y

    Note that this is only the left preconditioner and y is in physical input units.
    Also see `preconditioned_operator`, which includes the right preconditioner too.
    It also does not take into account a minus sign in the source if present.

    Args:
        domain: Domain object
        y: Input in source units
        out: output in scaled units
    """
    y.multiply(domain.pre_scale, out=out)
    domain.propagator(out, out=out)  # (L+1)⁻¹ pre y
    domain.medium(out, out=out)  # B (L+1)⁻¹ pre y
