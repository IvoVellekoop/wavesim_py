import wavesim.functions
from .domain import Domain
from .numpyengine import Array
from .utilities import is_zero
from matplotlib import pyplot as plt


def run_algorithm(
    domain: Domain, source: Array, alpha=0.75, max_iterations=1000, threshold=1.0e-6, full_residuals=False
):
    """WaveSim update

    :param domain: Helmholtz base parameters
    :param source: source field
    :param alpha: relaxation parameter for the Richardson iteration
    :param max_iterations: maximum number of iterations
    :param threshold: threshold for the residual norm
    :param full_residuals: when True, returns list of residuals for all iterations. Otherwise, returns final residual
    :return: u, iteration count, residuals"""

    # Reset the field u to zero
    x = domain.allocate(0.0)
    tmp = domain.allocate()

    # compute initial residual norm (with preconditioned source) for normalization
    preconditioner(domain, source, out=tmp)  # [x] = B(L+1)⁻¹y
    init_norm_inv = 1.0 / domain.inner_product(tmp, tmp)  # inverse of initial norm: 1 / norm([x])

    # save list of residuals if requested
    residuals = [] if full_residuals else None

    for i in range(max_iterations):
        residual_norm = preconditioned_iteration(
            domain, x, source=source, out=x, tmp=tmp, alpha=alpha, compute_norm2=True
        )
        # normalize residual norm with preconditioned source (i.e., with norm of B(L+1)⁻¹y)
        residual_norm = residual_norm * init_norm_inv  # norm(B(x - (L+1)⁻¹ (B·x + c·y))) / norm(B(L+1)⁻¹y)
        print(".", end="", flush=True) if (i + 1) % 100 == 0 else None
        residuals.append(residual_norm) if full_residuals else None
        if residual_norm < threshold:
            break

    # return u and u_iter cropped to roi, residual arrays, and state object with information on run
    return x.gather(), (i + 1), residuals if full_residuals else residual_norm


def preconditioned_iteration(
    domain, x: Array, *, source: Array, out: Array, tmp: Array, alpha=0.75, compute_norm2=False
):
    """Run one preconditioned iteration.

    Args:
        domain: Domain object
        x: slot holding input x. This slot will be overwritten!
        out: output slot that will receive the result
        source: slot holding the source term
        tmp: slot for temporary storage. Cannot be equal to x, may be equal to slot_out
        alpha: relaxation parameter for the Richardson iteration
        compute_norm2: when True, returns the squared norm of the residual. Otherwise, returns 0.0

    Richardson iteration:
        x -> x + α (y - A x)

    Preconditioned Richardson iteration:
        x -> x + α Γ⁻¹ (y - A x)
            = x + α c B (L+1)⁻¹ (y - A x)
            = x + α c B (L+1)⁻¹ (y - c⁻¹ [L+V] x)
            = x + α c B (L+1)⁻¹ (y + c⁻¹ [1-V] x - c⁻¹ [L+1] x)
            = x + α B [(L+1)⁻¹ (c y + B x) - x]
            = x - α B x + α B (L+1)⁻¹ (c y + B x)
    """
    if tmp is x:
        raise ValueError("x and slot_tmp should be different")

    medium = domain.medium
    propagator = domain.propagator

    medium(x, out=tmp)  # [tmp] = B·x
    mix(1.0, tmp, wavesim.functions.scale, source, out=out)  # [tmp] = B·x + c·y
    propagator(tmp, out=tmp)  # [tmp] = (L+1)⁻¹ (B·x + c·y)
    subtract(x, tmp, out=tmp)  # [tmp] = x - (L+1)⁻¹ (B·x + c·y)
    medium(tmp, out=tmp)  # [tmp] = B(x - (L+1)⁻¹ (B·x + c·y))
    # optionally compute norm of residual of preconditioned system
    retval = inner_product(tmp, tmp) if compute_norm2 else 0.0
    mix(1.0, x, -alpha, tmp, out=out)  # [out] = x - α B x + α B (L+1)⁻¹ (B·x + c·y)
    return retval


def forward(domain: Domain, x: Array, *, out: Array):
    """Evaluates the forward operator A= c⁻¹ (L + V)

    Args:
        domain: Domain object
        x: Input.This array will be overwritten!
        out: output slot that will receive A x
    """
    if x is out:
        raise ValueError("input and output must be different")

    domain.medium(x, out=out)  # (1-V) x
    domain.inverse_propagator(x, out=x)  # (L+1) x
    domain.mix(1.0 / domain.scale, x, -1.0 / domain.scale, out, out=out)  # c⁻¹ (L+V) x


def preconditioned_operator(domain: Domain, x: Array, *, out: Array):
    """Evaluates the preconditioned operator Γ⁻¹ A

    Where Γ⁻¹ = c B (L+1)⁻¹

    Note: the scale factor c that makes A accretive and V a contraction is
       included in the preconditioner. The Richardson step size is _not_.

    Operator A is the original non-scaled operator, and we have (L+V) = c A
    Then:

        Γ⁻¹ A    = c B (L+1)⁻¹ A
                    = c B (L+1)⁻¹ c⁻¹ (L+V)
                    = B (L+1)⁻¹ (L+V)
                    = B (L+1)⁻¹ ([L+1] - [1-V])
                    = B - B (L+1)⁻¹ B

    Args:
        domain: Domain object
        x: slot holding input x. This slot will be overwritten!
        out: output slot that will receive A x
    """
    if x is out:
        raise ValueError("x and slot_out must be different")

    domain.medium(x, out=x)  # B x
    domain.propagator(x, out=out)  # (L+1)⁻¹ B x
    domain.medium(out, out=out)  # B (L+1)⁻¹ B x
    domain.subtract(x, out, out=out)  # B - B (L+1)⁻¹ B x


def preconditioner(domain: Domain, x: Array, *, out: Array):
    """Evaluates Γ⁻¹ = c B(L+1)⁻¹

    Args:
        domain: Domain object
        x: Input.
        out: output array that will receive A x
    """
    domain.propagator(x, out=out)  # (L+1)⁻¹ x
    domain.medium(out, out=out)  # B (L+1)⁻¹ x
    domain.scalar_multiply(domain.scale, out, out=out)  # c B (L+1)⁻¹ x


def domain_operator(domain: Domain, function: str, **kwargs):
    """Constructs various operators by combining calls to 'medium', 'propagator', etc.

    todo: this is currently very inefficient because of the overhead of copying data to and from the device
    """

    def potential_(dom, x, out):
        dom.medium(x, out=out)
        wavesim.functions.subtract(x, out, out=out)

    fn = {
        "medium": domain.medium,
        "propagator": domain.propagator,
        "inverse_propagator": domain.inverse_propagator,
        "potential": potential_,
        "forward": lambda x, out: forward(domain, x, out=out),
        "preconditioned_operator": lambda x, out: preconditioned_operator(domain, x, out=out),
        "preconditioner": lambda x, out: preconditioner(domain, x, out=out),
        "richardson": lambda x, out: preconditioned_iteration(domain, x, out, out=out, **kwargs),
    }[function]

    def operator_(x):
        a = domain.allocate(x)
        out = domain.allocate()
        fn(a, out=out)
        return out.gather()

    return operator_
