"""Numerical extents and grids for parent redshift distributions."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats
from scipy.optimize import brentq

from binny.axes.grids import linear_grid
from binny.nz.models import _validate_tabulated_inputs
from binny.nz.registry import _mixture_weights, get_model, nz_model
from binny.utils.normalization import (
    cdf_from_curve,
    weighted_quantile_from_cdf,
)
from binny.utils.types import FloatArray
from binny.utils.validators import (
    validate_finite_float,
    validate_grid_spec,
    validate_n_bins,
    validate_positive_float,
    validate_same_shape,
)

__all__ = ["nz_upper_bound", "nz_grid"]


def _conditional_upper_bound(
    distribution: Any,
    tail_tolerance: float,
) -> float:
    """Return an upper quantile conditional on nonnegative redshift."""
    mass = distribution.sf(0.0)

    if not np.isfinite(mass) or mass <= 0.0:
        raise ValueError("Distribution has no resolvable positive-redshift mass.")

    return float(distribution.isf(tail_tolerance * mass))


def _mixture_upper_bound(
    params: dict[str, Any],
    tail_tolerance: float,
) -> float:
    """Return the conditional upper quantile of a Gaussian mixture."""
    mus = np.asarray(params["mus"], dtype=np.float64)
    sigmas = np.asarray(params["sigmas"], dtype=np.float64)
    weights = params.get("weights")

    if weights is None:
        weights = np.ones_like(mus)

    weights = np.asarray(weights, dtype=np.float64)

    validate_same_shape(mus, sigmas, name_a="mus", name_b="sigmas")
    validate_same_shape(mus, weights, name_a="mus", name_b="weights")

    if (
        mus.ndim != 1
        or mus.size == 0
        or not np.all(np.isfinite(mus))
        or not np.all(np.isfinite(sigmas))
        or not np.all(np.isfinite(weights))
        or np.any(sigmas <= 0.0)
        or np.any(weights < 0.0)
        or not np.any(weights > 0.0)
    ):
        raise ValueError("Invalid Gaussian mixture parameters.")

    active = weights > 0.0
    mus = mus[active]
    sigmas = sigmas[active]
    weights = weights[active]

    distributions = stats.norm(loc=mus, scale=sigmas)
    masses = weights * sigmas
    masses /= np.sum(masses)

    positive_mass = np.dot(masses, distributions.sf(0.0))

    if positive_mass <= 0.0:
        raise ValueError("Mixture has no resolvable positive-redshift mass.")

    target = tail_tolerance * positive_mass
    upper = float(np.max(distributions.isf(target)))

    def residual(z: float) -> float:
        return float(np.dot(masses, distributions.sf(z)) - target)

    return float(brentq(residual, 0.0, upper))


def _numerical_upper_bound(
    model: str,
    params: dict[str, Any],
    tail_tolerance: float,
    reference_z_max: float,
    n_reference: int,
) -> float:
    """Return an upper quantile within a finite reference domain."""
    upper = validate_positive_float(reference_z_max, "reference_z_max")
    _, _, n_reference = validate_grid_spec(0.0, upper, n_reference)
    validate_n_bins(n_reference, allow_one=False)

    z = linear_grid(0.0, upper, n_reference)
    nz = nz_model(model, z, **params)

    cdf, norm = cdf_from_curve(z, nz)

    if not np.isfinite(norm):
        raise ValueError("Reference distribution must have finite mass.")

    return weighted_quantile_from_cdf(
        z,
        cdf,
        norm,
        1.0 - tail_tolerance,
    )


def nz_upper_bound(
    model: str,
    /,
    *,
    tail_tolerance: float = 1e-4,
    reference_z_max: float | None = None,
    n_reference: int = 10001,
    **params: Any,
) -> float:
    """Return a numerical upper bound for a redshift distribution.

    Analytical distributions retain at least ``1 - tail_tolerance``
    of their population conditional on nonnegative redshift.
    Compact and tabulated distributions retain their full support.

    Luminosity-function distributions require a finite reference domain.

    Args:
        model: Registered redshift-distribution model.
        tail_tolerance: Maximum excluded upper-tail population fraction.
        reference_z_max: Upper reference limit for numerical integration
            of luminosity-function distributions.
        n_reference: Number of reference integration points.
        **params: Model-specific parameters.

    Returns:
        Upper redshift bound.

    Raises:
        ValueError: If the distribution or tolerance is invalid.
    """
    model = str(model).lower()
    get_model(model)

    if not 0.0 < tail_tolerance < 1.0:
        raise ValueError("tail_tolerance must lie between zero and one.")

    if model in {"smail", "shifted_smail", "schechter"}:
        z0 = validate_positive_float(params["z0"], "z0")
        alpha = validate_finite_float(params["alpha"], "alpha")
        beta = 1.0 if model == "schechter" else params["beta"]
        beta = validate_positive_float(beta, "beta")
        shape = validate_positive_float((alpha + 1.0) / beta, "shape")
        shift = params.get("z_shift", 0.0) if model == "shifted_smail" else 0.0
        shift = validate_finite_float(shift, "z_shift")

        distribution = stats.gengamma(
            a=shape,
            c=beta,
            loc=shift,
            scale=z0,
        )

    elif model == "gamma":
        distribution = stats.gamma(
            a=validate_positive_float(params["k"], "k"),
            scale=validate_positive_float(params["theta"], "theta"),
        )

    elif model == "gaussian":
        distribution = stats.norm(
            loc=validate_finite_float(params["mu"], "mu"),
            scale=validate_positive_float(params["sigma"], "sigma"),
        )

    elif model == "lognormal":
        distribution = stats.lognorm(
            s=validate_positive_float(params["sigma_ln"], "sigma_ln"),
            scale=np.exp(validate_finite_float(params["mu_ln"], "mu_ln")),
        )

    elif model == "skew_normal":
        distribution = stats.skewnorm(
            a=validate_finite_float(params["alpha"], "alpha"),
            loc=validate_finite_float(params["xi"], "xi"),
            scale=validate_positive_float(params["omega"], "omega"),
        )

    elif model == "student_t":
        distribution = stats.t(
            df=validate_positive_float(params["nu"], "nu"),
            loc=validate_finite_float(params["mu"], "mu"),
            scale=validate_positive_float(params["sigma"], "sigma"),
        )

    elif model == "gaussian_mixture":
        return _mixture_upper_bound(params, tail_tolerance)

    elif model == "mixture":
        components = params["components"]
        weights = _mixture_weights(components)

        return max(
            nz_upper_bound(
                component["model"],
                tail_tolerance=tail_tolerance,
                reference_z_max=reference_z_max,
                n_reference=n_reference,
                **component.get("params", {}),
            )
            for component, weight in zip(components, weights, strict=True)
            if weight > 0.0
        )

    elif model in {"tophat", "volume_limited"}:
        lower = validate_finite_float(params["zmin"], "zmin")
        upper = validate_positive_float(params["zmax"], "zmax")

        if model == "volume_limited" and lower < 0.0:
            raise ValueError("zmin must be non-negative.")

        if upper <= lower:
            raise ValueError("zmax must be greater than zmin.")

        return upper

    elif model in {"tabulated", "comoving_density"}:
        comoving = model == "comoving_density"
        density_key = "density_input" if comoving else "nz_input"

        _, nz, _, upper = _validate_tabulated_inputs(
            params["z_input"],
            params[density_key],
            params.get("interpolation", "linear"),
            params.get("extrapolation", "zero"),
            params.get("z_range"),
            comoving=comoving,
        )

        if not np.any(nz > 0.0):
            raise ValueError("Invalid tabulated redshift distribution.")

        return validate_positive_float(upper, "Upper tabulated redshift")

    elif model in {"lumfunc", "lf_nz", "luminosity_function"}:
        if reference_z_max is None:
            raise ValueError("Luminosity-function distributions require reference_z_max.")

        return _numerical_upper_bound(
            model,
            params,
            tail_tolerance,
            reference_z_max,
            n_reference,
        )

    else:
        raise ValueError(f"Unsupported extent model {model!r}.")

    upper = _conditional_upper_bound(distribution, tail_tolerance)

    return validate_positive_float(upper, "Upper redshift bound")


def nz_grid(
    model: str,
    /,
    *,
    tail_tolerance: float = 1e-4,
    max_step: float = 0.002,
    **params: Any,
) -> FloatArray:
    """Construct a linear grid covering a parent redshift distribution.

    Args:
        model: Registered redshift-distribution model.
        tail_tolerance: Maximum excluded upper-tail population fraction.
        max_step: Maximum spacing between consecutive redshift points.
        **params: Parameters forwarded to ``nz_upper_bound``.

    Returns:
        Redshift grid starting at zero and including the upper bound.
    """
    max_step = validate_positive_float(max_step, "max_step")

    upper = nz_upper_bound(
        model,
        tail_tolerance=tail_tolerance,
        **params,
    )

    intervals = upper / max_step

    if not np.isfinite(intervals):
        raise ValueError("Requested redshift grid is too large.")

    n = max(2, int(np.ceil(intervals)) + 1)
    validate_n_bins(n, allow_one=False)

    return linear_grid(0.0, upper, n)
