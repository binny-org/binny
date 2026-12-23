"""Photometric-redshift probability densities and assignment probabilities."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.special import erf

from binny.utils.broadcasting import as_per_bin
from binny.utils.types import FloatArray

__all__ = [
    "true_redshift_distribution",
    "photoz_assignment",
    "photoz_assignment_probability",
    "photoz_probability_density",
]


def _broadcast_photoz_params(
    n_bins: int,
    *,
    scatter_scale: Sequence[float] | float,
    mean_offset: Sequence[float] | float,
    mean_scale: Sequence[float] | float,
    outlier_frac: Sequence[float] | float,
    outlier_scatter_scale: Sequence[float] | float | None,
    outlier_mean_offset: Sequence[float] | float,
    outlier_mean_scale: Sequence[float] | float,
) -> list[dict[str, float | None]]:
    """Broadcast photo-z parameters to individual tomographic bins.

    Args:
        n_bins: Number of tomographic bins.
        scatter_scale: Core Gaussian scatter scale.
        mean_offset: Core Gaussian mean offset.
        mean_scale: Core Gaussian mean scale.
        outlier_frac: Outlier mixture fraction.
        outlier_scatter_scale: Optional outlier Gaussian scatter scale.
        outlier_mean_offset: Outlier Gaussian mean offset.
        outlier_mean_scale: Outlier Gaussian mean scale.

    Returns:
        List of parameter dictionaries, one per tomographic bin.
    """
    values = {
        "scatter_scale": scatter_scale,
        "mean_offset": mean_offset,
        "mean_scale": mean_scale,
        "outlier_frac": outlier_frac,
        "outlier_mean_offset": outlier_mean_offset,
        "outlier_mean_scale": outlier_mean_scale,
    }

    arrays = {name: as_per_bin(value, n_bins, name) for name, value in values.items()}

    if outlier_scatter_scale is None:
        outlier_scatter: list[float | None] = [None] * n_bins
    else:
        outlier_scatter = [
            float(value)
            for value in as_per_bin(
                outlier_scatter_scale,
                n_bins,
                "outlier_scatter_scale",
            )
        ]

    return [
        {
            **{name: float(array[i]) for name, array in arrays.items()},
            "outlier_scatter_scale": outlier_scatter[i],
        }
        for i in range(n_bins)
    ]


def photoz_probability_density(
    z: FloatArray,
    z_ph: FloatArray,
    scatter_scale: float,
    mean_offset: float,
    *,
    mean_scale: float = 1.0,
    outlier_frac: float = 0.0,
    outlier_scatter_scale: float | None = None,
    outlier_mean_offset: float = 0.0,
    outlier_mean_scale: float = 1.0,
) -> FloatArray:
    """Evaluate the conditional photometric-redshift probability density.

    The density is modeled as a Gaussian core with an optional Gaussian
    outlier component. True and photometric redshifts follow NumPy
    broadcasting rules.

    Args:
        z: True-redshift values.
        z_ph: Photometric-redshift values.
        scatter_scale: Core Gaussian scatter scale.
        mean_offset: Core Gaussian mean offset.
        mean_scale: Core Gaussian mean scale.
        outlier_frac: Outlier mixture fraction.
        outlier_scatter_scale: Outlier Gaussian scatter scale.
        outlier_mean_offset: Outlier Gaussian mean offset.
        outlier_mean_scale: Outlier Gaussian mean scale.

    Returns:
        Conditional probability density with the broadcast shape of
        the true and photometric redshift inputs.

    Raises:
        ValueError: If the photo-z parameters are invalid or an active
            Gaussian component has zero scatter.
    """
    z_arr = np.asarray(z, dtype=float)
    z_ph_arr = np.asarray(z_ph, dtype=float)

    if not (0.0 <= outlier_frac <= 1.0):
        raise ValueError("outlier_frac must lie in [0, 1].")

    if mean_scale <= 0.0:
        raise ValueError("mean_scale must be > 0.")

    if scatter_scale < 0.0:
        raise ValueError("scatter_scale must be >= 0.")

    if outlier_frac < 1.0 and scatter_scale == 0.0:
        raise ValueError(
            "scatter_scale must be > 0 for an active core density. "
            "Zero scatter corresponds to a Dirac delta."
        )

    if outlier_frac > 0.0:
        if outlier_mean_scale <= 0.0:
            raise ValueError("outlier_mean_scale must be > 0.")

        if outlier_scatter_scale is None:
            raise ValueError("outlier_scatter_scale must be set when outlier_frac > 0.")

        if outlier_scatter_scale <= 0.0:
            raise ValueError(
                "outlier_scatter_scale must be > 0 for an active outlier "
                "density. Zero scatter corresponds to a Dirac delta."
            )

    density = np.zeros(np.broadcast_shapes(z_arr.shape, z_ph_arr.shape))
    sqrt2pi = np.sqrt(2.0 * np.pi)

    if outlier_frac < 1.0:
        mu = mean_scale * z_arr - mean_offset
        sigma = np.maximum(scatter_scale * (1.0 + z_arr), 1e-10)
        residual = (z_ph_arr - mu) / sigma
        density += (1.0 - outlier_frac) * np.exp(-0.5 * residual**2) / (sqrt2pi * sigma)

    if outlier_frac > 0.0:
        mu = outlier_mean_scale * z_arr - outlier_mean_offset
        sigma = np.maximum(outlier_scatter_scale * (1.0 + z_arr), 1e-10)
        residual = (z_ph_arr - mu) / sigma
        density += outlier_frac * np.exp(-0.5 * residual**2) / (sqrt2pi * sigma)

    return density


def photoz_assignment_probability(
    z: FloatArray,
    bin_min: float,
    bin_max: float,
    scatter_scale: float,
    mean_offset: float,
    *,
    mean_scale: float = 1.0,
    outlier_frac: float = 0.0,
    outlier_scatter_scale: float | None = None,
    outlier_mean_offset: float = 0.0,
    outlier_mean_scale: float = 1.0,
    inclusive_right: bool = False,
) -> FloatArray:
    """Compute the probability of assignment to one photo-z bin.

    Args:
        z: True-redshift grid.
        bin_min: Lower observed photo-z edge.
        bin_max: Upper observed photo-z edge.
        scatter_scale: Core Gaussian scatter scale.
        mean_offset: Core Gaussian mean offset.
        mean_scale: Core Gaussian mean scale.
        outlier_frac: Outlier mixture fraction.
        outlier_scatter_scale: Outlier Gaussian scatter scale.
        outlier_mean_offset: Outlier Gaussian mean offset.
        outlier_mean_scale: Outlier Gaussian mean scale.
        inclusive_right: Whether to include the upper edge for zero scatter.

    Returns:
        Bin-assignment probabilities evaluated on the true-z grid.

    Raises:
        ValueError: If the photo-z parameters are invalid.
    """
    z_arr = np.asarray(z, dtype=float)

    if not (0.0 <= outlier_frac <= 1.0):
        raise ValueError("outlier_frac must lie in [0, 1].")

    if mean_scale <= 0.0:
        raise ValueError("mean_scale must be > 0.")
    if scatter_scale < 0.0:
        raise ValueError("scatter_scale must be >= 0.")

    outliers_enabled = outlier_frac > 0.0
    if outliers_enabled:
        if outlier_mean_scale <= 0.0:
            raise ValueError("outlier_mean_scale must be > 0.")
        if outlier_scatter_scale is None:
            raise ValueError(
                "outlier_scatter_scale must be set when outlier_frac > 0. "
                "Use 0.0 for a deterministic (no-uncertainty) outlier component."
            )
        if outlier_scatter_scale < 0.0:
            raise ValueError("outlier_scatter_scale must be >= 0.")

    p_core = _bin_prob_gaussian_photoz(
        z_arr,
        bin_min=bin_min,
        bin_max=bin_max,
        scatter_scale=scatter_scale,
        mean_offset=mean_offset,
        mean_scale=mean_scale,
        inclusive_right=inclusive_right,
    )

    if not outliers_enabled:
        return p_core

    p_out = _bin_prob_gaussian_photoz(
        z_arr,
        bin_min=bin_min,
        bin_max=bin_max,
        scatter_scale=outlier_scatter_scale,
        mean_offset=outlier_mean_offset,
        mean_scale=outlier_mean_scale,
        inclusive_right=inclusive_right,
    )

    return (1.0 - outlier_frac) * p_core + outlier_frac * p_out


def _bin_prob_gaussian_photoz(
    z: FloatArray,
    *,
    bin_min: float,
    bin_max: float,
    scatter_scale: float,
    mean_offset: float,
    mean_scale: float = 1.0,
    inclusive_right: bool = False,
) -> FloatArray:
    """Evaluate a Gaussian photo-z selection probability.

    Args:
        z: True-redshift grid.
        bin_min: Lower observed photo-z edge.
        bin_max: Upper observed photo-z edge.
        scatter_scale: Scatter scale multiplying ``1 + z``.
        mean_offset: Offset subtracted from the Gaussian mean.
        mean_scale: Multiplicative factor in the Gaussian mean.
        inclusive_right: Whether to include the upper edge for zero scatter.

    Returns:
        Probability of assignment to the observed bin.

    Raises:
        ValueError: If scatter_scale is negative.
    """
    z_arr = np.asarray(z, dtype=float)

    if scatter_scale < 0.0:
        raise ValueError("scatter_scale must be >= 0.")

    mu = mean_scale * z_arr - mean_offset

    if scatter_scale == 0.0:
        upper = mu <= bin_max if inclusive_right else mu < bin_max
        return ((mu >= bin_min) & upper).astype(np.float64)

    sigma = np.maximum(scatter_scale * (1.0 + z_arr), 1e-10)

    sqrt2 = np.sqrt(2.0)
    t_max = (bin_max - mu) / (sqrt2 * sigma)
    t_min = (bin_min - mu) / (sqrt2 * sigma)

    return 0.5 * (erf(t_max) - erf(t_min))


def photoz_assignment(
    z: FloatArray,
    edges: FloatArray,
    *,
    scatter_scale: Sequence[float] | float = 0.0,
    mean_offset: Sequence[float] | float = 0.0,
    mean_scale: Sequence[float] | float = 1.0,
    outlier_frac: Sequence[float] | float = 0.0,
    outlier_scatter_scale: Sequence[float] | float | None = None,
    outlier_mean_offset: Sequence[float] | float = 0.0,
    outlier_mean_scale: Sequence[float] | float = 1.0,
) -> FloatArray:
    """Return photo-z bin-assignment probabilities.

    Model parameters may be specified globally or independently
    for each tomographic bin.

    Args:
        z: True-redshift grid.
        edges: Bin edges in observed photo-z space.
        scatter_scale: Core Gaussian scatter scale.
        mean_offset: Core Gaussian mean offset.
        mean_scale: Core Gaussian mean scale.
        outlier_frac: Outlier mixture fraction.
        outlier_scatter_scale: Outlier Gaussian scatter scale.
        outlier_mean_offset: Outlier Gaussian mean offset.
        outlier_mean_scale: Outlier Gaussian mean scale.

    Returns:
        Selection probabilities with shape ``(n_bins, n_z)``.
    """
    z_arr = np.asarray(z, dtype=float)
    edges_arr = np.asarray(edges, dtype=float)
    n_bins = edges_arr.size - 1

    params = _broadcast_photoz_params(
        n_bins,
        scatter_scale=scatter_scale,
        mean_offset=mean_offset,
        mean_scale=mean_scale,
        outlier_frac=outlier_frac,
        outlier_scatter_scale=outlier_scatter_scale,
        outlier_mean_offset=outlier_mean_offset,
        outlier_mean_scale=outlier_mean_scale,
    )

    return np.stack(
        [
            photoz_assignment_probability(
                z_arr,
                bin_min=float(edges_arr[i]),
                bin_max=float(edges_arr[i + 1]),
                inclusive_right=(i == n_bins - 1),
                **params[i],
            )
            for i in range(n_bins)
        ],
        axis=0,
    )


def true_redshift_distribution(
    z: FloatArray,
    nz: FloatArray,
    bin_min: float,
    bin_max: float,
    scatter_scale: float,
    mean_offset: float,
    *,
    mean_scale: float = 1.0,
    outlier_frac: float = 0.0,
    outlier_scatter_scale: float | None = None,
    outlier_mean_offset: float = 0.0,
    outlier_mean_scale: float = 1.0,
) -> FloatArray:
    """Computes the true-redshift distribution for a single photo-z bin.

    The photo-z-selected true-redshift distribution is
    ``n_bin(z) = n(z) * P(bin | z)``,
    where ``n(z)`` is the parent distribution and ``P(bin | z)` is the
    probability that an object at true redshift ``z`` falls into the photo-z bin.
    The probability is modeled with a Gaussian core photo-z relation, with an
    optional Gaussian outlier component controlled by outlier_frac and the
    corresponding outlier parameters.

    Args:
        z: True-redshift grid.
        nz: Parent distribution evaluated on ``z``.
        bin_min: Lower photo-z edge for the bin.
        bin_max: Upper photo-z edge for the bin.
        scatter_scale: Core photo-z scatter scale.
        mean_offset: Core photo-z mean offset.
        mean_scale: Core photo-z mean scale.
        outlier_frac: Outlier mixture fraction.
        outlier_scatter_scale: Outlier scatter scale.
        outlier_mean_offset: Outlier mean offset.
        outlier_mean_scale: Outlier mean scale.

    Returns:
        Photo-z-selected true-redshift distribution evaluated on ``z``.

    Raises:
        ValueError: If ``outlier_frac`` is outside [0, 1], if required outlier
            parameters are missing, or if any active scale parameter is invalid.
    """
    z_arr = np.asarray(z, dtype=float)
    n_arr = np.asarray(nz, dtype=float)

    p_bin = photoz_assignment_probability(
        z_arr,
        bin_min=bin_min,
        bin_max=bin_max,
        scatter_scale=scatter_scale,
        mean_offset=mean_offset,
        mean_scale=mean_scale,
        outlier_frac=outlier_frac,
        outlier_scatter_scale=outlier_scatter_scale,
        outlier_mean_offset=outlier_mean_offset,
        outlier_mean_scale=outlier_mean_scale,
    )

    return n_arr * p_bin
