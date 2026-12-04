"""Basic statistics of binned redshift distributions.

This module provides two families of diagnostics for tomographic bin curves:

- **Shape statistics**: summaries that depend only on the *shape* of each bin curve
  (moments, quantiles, peaks, centers, in-range fractions). These are safe to compute
  even when each bin curve is individually normalized.

- **Population statistics**: quantities that depend on *relative bin populations*
  (fractions, optional surface densities and counts). In Binny, these should be taken
  from tomographic-builder metadata (photo-z / spec-z), not inferred from normalized
  bin curves.

The public entry points are :func:`shape_stats` and :func:`population_stats`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from binny.utils.metadata import round_floats
from binny.utils.normalization import cdf_from_curve, weighted_quantile_from_cdf
from binny.utils.validators import validate_axis_and_weights

__all__ = [
    "bin_moments",
    "bin_quantiles",
    "bin_centers",
    "comoving_density_per_bin",
    "galaxy_fraction_per_bin",
    "angular_count_per_bin",
    "angular_density_per_bin",
    "in_range_fraction",
    "in_range_fraction_per_bin",
    "peak_flags",
    "peak_flags_per_bin",
    "parent_stats",
    "population_stats",
    "shape_stats",
]


def _bin_widths(bin_edges: np.ndarray) -> list[float]:
    """Compute bin widths from bin edges."""
    w = np.diff(np.asarray(bin_edges, dtype=float))
    return [float(x) for x in w]


def _width_summary(widths: list[float]) -> dict[str, float]:
    """Compute summary statistics for bin widths."""
    w = np.asarray(widths, dtype=float)
    return {
        "min": float(np.min(w)),
        "max": float(np.max(w)),
        "mean": float(np.mean(w)),
        "std": float(np.std(w)),
    }


def _equidistant_score(widths: list[float]) -> float:
    """Compute the equidistant width score."""
    w = np.asarray(widths, dtype=float)
    m = float(np.mean(w))
    if m <= 0.0:
        return 0.0
    return float(np.max(np.abs(w - m)) / m)


def bin_moments(z: Any, nz_bin: Any) -> dict[str, float]:
    """Compute standard shape summaries for a single bin curve.

    The input is a redshift grid ``z`` and a corresponding bin curve ``nz_bin``
    evaluated on that grid. The curve is treated as a nonnegative weight function;
    it does *not* need to be normalized.

    Returned keys:
        - ``"mean"``: weighted mean redshift.
        - ``"median"``: weighted median redshift.
        - ``"mode"``: redshift value on the input grid where ``nz_bin`` is maximal.
        - ``"std"``: weighted standard deviation.
        - ``"skewness"``: standardized third central moment (dimensionless).
        - ``"kurtosis"``: standardized fourth central moment minus 3 (dimensionless).
        - ``"iqr"``: interquartile range (q75 - q25).
        - ``"width_68"``: central 68% interval width (q84 - q16).

    Notes:
        - Percentile-based summaries depend on the sampling of the grid.
        - The mode is grid-dependent by definition.

    Args:
        z: One-dimensional redshift grid.
        nz_bin: Bin curve values evaluated on ``z``.

    Returns:
        Dictionary of summary statistics.

    Raises:
        ValueError: If the total weight (integral of ``nz_bin``) is not positive.
    """
    z_arr, nz_arr = validate_axis_and_weights(z, nz_bin)

    norm = float(np.trapezoid(nz_arr, x=z_arr))
    if norm <= 0.0:
        raise ValueError("Total weight must be positive.")

    mean = float(np.trapezoid(z_arr * nz_arr, x=z_arr) / norm)

    # Central moments
    m2 = float(np.trapezoid(((z_arr - mean) ** 2) * nz_arr, x=z_arr) / norm)
    m3 = float(np.trapezoid(((z_arr - mean) ** 3) * nz_arr, x=z_arr) / norm)
    m4 = float(np.trapezoid(((z_arr - mean) ** 4) * nz_arr, x=z_arr) / norm)

    std = float(np.sqrt(max(m2, 0.0)))

    if std > 0.0:
        skewness = float(m3 / (std**3))
        kurtosis = float(m4 / (std**4) - 3.0)
    else:
        skewness = 0.0
        kurtosis = 0.0

    mode = float(z_arr[int(np.nanargmax(nz_arr))])

    # Quantiles for median + effective widths
    cdf, norm2 = cdf_from_curve(z_arr, nz_arr)
    q16 = weighted_quantile_from_cdf(z_arr, cdf, norm2, 0.16)
    q25 = weighted_quantile_from_cdf(z_arr, cdf, norm2, 0.25)
    q50 = weighted_quantile_from_cdf(z_arr, cdf, norm2, 0.50)
    q75 = weighted_quantile_from_cdf(z_arr, cdf, norm2, 0.75)
    q84 = weighted_quantile_from_cdf(z_arr, cdf, norm2, 0.84)

    iqr = float(q75 - q25)
    width_68 = float(q84 - q16)

    return {
        "mean": mean,
        "median": float(q50),
        "mode": mode,
        "std": std,
        "skewness": skewness,
        "kurtosis": kurtosis,
        "iqr": iqr,
        "width_68": width_68,
    }


def bin_quantiles(z: Any, nz_bin: Any, qs: Sequence[float]) -> dict[float, float]:
    """Compute weighted quantiles of a single bin curve.

    The curve ``nz_bin`` is treated as a nonnegative weight curve evaluated on ``z``.
    For each requested quantile ``q`` in ``[0, 1]``, this returns the redshift value
    where the cumulative integral reaches ``q`` of the total weight.

    Args:
        z: One-dimensional redshift grid.
        nz_bin: Bin curve values evaluated on ``z``.
        qs: Quantiles to compute, as fractions between 0 and 1.

    Returns:
        Mapping from each requested quantile to the corresponding redshift value.

    Raises:
        ValueError: If any q is outside [0, 1].
        ValueError: If the total weight is not positive.
    """
    z_arr, nz_arr = validate_axis_and_weights(z, nz_bin)
    cdf, norm = cdf_from_curve(z_arr, nz_arr)

    out: dict[float, float] = {}
    for q in qs:
        out[float(q)] = weighted_quantile_from_cdf(z_arr, cdf, norm, float(q))
    return out


def bin_centers(
    z: Any,
    bins: Mapping[int, Any],
    *,
    method: str = "mean",
    decimal_places: int | None = 2,
) -> dict[int, float]:
    """Compute one center value per tomographic bin.

    Supported methods:
        - ``"mean"``: weighted mean redshift.
        - ``"median"``: weighted median redshift.
        - ``"mode"``: grid-point mode.
        - ``"pXX"``: weighted percentile, where XX is between 0 and 100
            (e.g. ``"p50"``).

    Args:
        z: One-dimensional redshift grid shared by all bins.
        bins: Mapping from bin index to bin curves evaluated on ``z``.
        method: Center definition.
        decimal_places: If not None, round each returned center to this many decimal
            places. If None, return full-precision floats.

    Returns:
        Mapping from bin index to the chosen center value.

    Raises:
        ValueError: If method is invalid.
        ValueError: If any bin has non-positive total weight when needed.
    """
    method_l = method.lower()

    percentile: float | None = None
    if method_l.startswith("p") and len(method_l) > 1:
        try:
            percentile = float(method_l[1:])
        except ValueError as e:
            raise ValueError('percentile methods must look like "p50" or "p16".') from e
        if not (0.0 <= percentile <= 100.0):
            raise ValueError("percentile in method='pXX' must be between 0 and 100.")

    centers: dict[int, float] = {}
    for bin_idx, distribution in bins.items():
        idx = int(bin_idx)

        if percentile is not None:
            q = percentile / 100.0
            val = float(bin_quantiles(z, distribution, [q])[q])
        else:
            stats = bin_moments(z, distribution)
            if method_l in {"mean", "median", "mode"}:
                key = "median" if method_l == "median" else method_l
                val = float(stats[key])
            else:
                raise ValueError('method must be "mean", "median", "mode", or "pXX".')

        centers[idx] = round(val, int(decimal_places)) if decimal_places is not None else val

    return centers


def in_range_fraction(z: Any, nz_bin: Any, z_min: float, z_max: float) -> float:
    """Compute the fraction of a bin curve contained in a redshift range.

    This integrates ``nz_bin`` over the full grid and over ``[z_min, z_max]`` and
    returns ``inside / total``.

    Args:
        z: One-dimensional redshift grid.
        nz_bin: Bin curve values evaluated on ``z``.
        z_min: Lower bound of the range.
        z_max: Upper bound of the range.

    Returns:
        Fraction of the total bin weight contained in ``[z_min, z_max]``.

    Raises:
        ValueError: If ``z_max <= z_min``.
        ValueError: If the total weight is not positive.
    """
    if not (z_max > z_min):
        raise ValueError("z_max must be greater than z_min.")

    z_arr, nz_arr = validate_axis_and_weights(z, nz_bin)
    total = float(np.trapezoid(nz_arr, x=z_arr))
    if total <= 0.0:
        raise ValueError("Total weight must be positive.")

    mask = (z_arr >= float(z_min)) & (z_arr <= float(z_max))
    if mask.sum() < 2:
        return 0.0

    inside = float(np.trapezoid(nz_arr[mask], x=z_arr[mask]))
    return float(inside / total)


def in_range_fraction_per_bin(
    z: Any,
    bins: Mapping[int, Any],
    bin_edges: Mapping[int, tuple[float, float]] | Sequence[float],
) -> dict[int, float]:
    """Compute the in-range fraction for each bin given nominal edges.

    ``bin_edges`` can be either:
        - mapping ``{bin_idx: (z_min, z_max)}``, or
        - a sequence of edges ``[e0, e1, ..., eN]`` where bin ``i`` uses
          ``[e_i, e_{i+1}]``.

    Args:
        z: One-dimensional redshift grid shared by all bins.
        bins: Mapping from bin index to bin curves evaluated on ``z``.
        bin_edges: Nominal edges mapping or edge sequence.

    Returns:
        Mapping from bin index to fraction of its weight inside its nominal range.

    Raises:
        ValueError: If required edges are missing or malformed.
    """
    indices = sorted(int(i) for i in bins.keys())

    edges_map: dict[int, tuple[float, float]] = {}
    if isinstance(bin_edges, Mapping):
        for idx in indices:
            try:
                lo, hi = bin_edges[idx]
            except KeyError as e:
                raise ValueError(f"bin_edges is missing bin index {e.args[0]}.") from e
            edges_map[idx] = (float(lo), float(hi))
    else:
        edges_arr = np.asarray(bin_edges, dtype=float)
        if edges_arr.ndim != 1 or edges_arr.size < 2:
            raise ValueError("bin_edges must be a 1D sequence with length at least 2.")
        for idx in indices:
            if idx + 1 >= edges_arr.size:
                raise ValueError("bin_edges sequence is too short for the bin indices.")
            edges_map[idx] = (float(edges_arr[idx]), float(edges_arr[idx + 1]))

    return {i: in_range_fraction(z, bins[i], *edges_map[i]) for i in indices}


def peak_flags(
    z: Any,
    nz_bin: Any,
    *,
    min_rel_height: float = 0.1,
) -> dict[str, float | None]:
    """Compute simple peak diagnostics for a single bin curve.

    A point is treated as a peak if it is greater than its immediate neighbors.
    Peaks below ``min_rel_height * global_max`` are ignored.

    Returned keys:
        - ``"mode"``: redshift of the global maximum on the grid.
        - ``"mode_height"``: curve value at the mode.
        - ``"num_peaks"``: number of detected peaks passing the height cut.
        - ``"second_peak_ratio"``: second-highest peak height divided by the highest
          (None if no second peak).
    """
    z_arr, nz_arr = validate_axis_and_weights(z, nz_bin)

    i0 = int(np.nanargmax(nz_arr))
    mode = float(z_arr[i0])
    maxv = float(nz_arr[i0])

    # Degenerate / invalid
    if not np.isfinite(maxv) or maxv <= 0.0:
        return {
            "mode": mode,
            "mode_height": float(maxv),
            "num_peaks": 0.0,
            "second_peak_ratio": None,
        }

    # Too short to define local maxima robustly; treat as single-peaked.
    if nz_arr.size < 3:
        return {
            "mode": mode,
            "mode_height": float(maxv),
            "num_peaks": 1.0,
            "second_peak_ratio": None,
        }

    # Candidate local maxima indices (1..n-2)
    left = nz_arr[1:-1] > nz_arr[:-2]
    right = nz_arr[1:-1] >= nz_arr[2:]
    peak_idx = np.where(left & right)[0] + 1

    if peak_idx.size == 0:
        return {
            "mode": mode,
            "mode_height": float(maxv),
            "num_peaks": 0.0,
            "second_peak_ratio": None,
        }

    heights = nz_arr[peak_idx]

    # Height cut relative to global maximum (safe under normalization)
    keep = heights >= float(min_rel_height) * maxv
    heights = heights[keep]

    if heights.size == 0:
        return {
            "mode": mode,
            "mode_height": float(maxv),
            "num_peaks": 0.0,
            "second_peak_ratio": None,
        }

    heights_sorted = np.sort(heights)[::-1]

    second_ratio: float | None = None
    if heights_sorted.size >= 2 and heights_sorted[0] > 0.0:
        second_ratio = float(heights_sorted[1] / heights_sorted[0])

    return {
        "mode": mode,
        "mode_height": float(maxv),
        "num_peaks": float(heights_sorted.size),
        "second_peak_ratio": second_ratio,
    }


def peak_flags_per_bin(
    z: Any,
    bins: Mapping[int, Any],
    *,
    min_rel_height: float = 0.1,
) -> dict[int, dict[str, float | None]]:
    """Compute peak diagnostics for each bin curve."""
    return {
        int(i): peak_flags(z, bins[i], min_rel_height=min_rel_height) for i in sorted(bins.keys())
    }


def galaxy_fraction_per_bin(
    meta: Mapping[str, Any],
    *,
    fraction_mode: str = "parent",
) -> dict[int, float]:
    """Extract population fractions from tomography metadata.

    Args:
        meta: Tomography metadata containing per-bin population fractions.
        fraction_mode: Parent fractions or normalized selected-bin contributions.
            Supported values are "parent" and "selected".

    Returns:
        Mapping from bin index to population fraction.

    Raises:
        ValueError: If fractions or the fraction mode are invalid.
    """
    if fraction_mode not in {"parent", "selected"}:
        raise ValueError("fraction_mode must be 'parent' or 'selected'.")

    bins_meta = meta.get("bins")

    if not isinstance(bins_meta, Mapping):
        raise ValueError("metadata must contain a mapping 'bins'.")

    frac = bins_meta.get("frac_per_bin")

    if not isinstance(frac, Mapping):
        raise ValueError("metadata must contain a mapping 'bins.frac_per_bin'.")

    if not frac:
        raise ValueError("Population fractions must not be empty.")

    out = {int(k): float(v) for k, v in frac.items()}

    if len(out) != len(frac):
        raise ValueError("Population fractions contain duplicate bin indices.")

    if any(not np.isfinite(f) or f < 0.0 for f in out.values()):
        raise ValueError("Population fractions must be finite and non-negative.")

    if fraction_mode == "parent":
        return out

    total = float(sum(out.values()))

    if not np.isfinite(total) or total <= 0.0:
        raise ValueError("Sum of metadata frac_per_bin must be positive and finite.")

    return {i: f / total for i, f in out.items()}


def angular_count_per_bin(
    angular_density_per_bin: Mapping[int, float],
    survey_area_arcmin2: float,
) -> dict[int, float]:
    """Convert angular number densities to effective population counts.

    Args:
        angular_density_per_bin: Per-bin densities in galaxies per square arcminute.
        survey_area_arcmin2: Survey area in square arcminutes.

    Returns:
        Effective population counts per bin.

    Raises:
        ValueError: If densities or survey area are invalid.
    """
    if not np.isfinite(survey_area_arcmin2) or survey_area_arcmin2 <= 0.0:
        raise ValueError("survey_area_arcmin2 must be positive and finite.")

    out: dict[int, float] = {}

    for idx, density in angular_density_per_bin.items():
        density = float(density)

        if not np.isfinite(density) or density < 0.0:
            raise ValueError(f"angular_density_per_bin[{idx}] must be non-negative and finite.")

        out[int(idx)] = density * float(survey_area_arcmin2)

    return out


def angular_density_per_bin(
    metadata: Mapping[str, Any],
    angular_density_total: float,
    *,
    fraction_mode: str,
) -> dict[int, float]:
    """Allocate total angular number density across tomographic bins.

    Args:
        metadata: Tomography metadata containing population fractions.
        angular_density_total: Total density in galaxies per square arcminute.
        fraction_mode: Population convention of the supplied total density.
            Supported values are "parent" and "selected".

    Returns:
        Per-bin angular densities in galaxies per square arcminute.

    Raises:
        ValueError: If the density or population fractions are invalid.
    """
    if not np.isfinite(angular_density_total) or angular_density_total < 0.0:
        raise ValueError("angular_density_total must be non-negative and finite.")

    fractions = galaxy_fraction_per_bin(
        metadata,
        fraction_mode=fraction_mode,
    )

    return {i: float(angular_density_total) * fraction for i, fraction in fractions.items()}


def shape_stats(
    z: Any,
    bins: Mapping[int, Any],
    *,
    center_method: str = "mean",
    decimal_places: int | None = 2,
    quantiles: Sequence[float] = (0.16, 0.50, 0.84),
    min_rel_height: float = 0.1,
    bin_edges: Mapping[int, tuple[float, float]] | Sequence[float] | None = None,
) -> dict[str, Any]:
    """Compute shape-only summary statistics for tomographic bin curves.

    This function computes redshift-shape diagnostics that depend only on the
    per-bin curve shapes, not on relative bin populations. It is safe to call on
    individually normalized bin PDFs.

    Per bin, it returns:
        - moments from :func:`bin_moments`
        - quantiles from :func:`bin_quantiles`
        - peak diagnostics from :func:`peak_flags`
        - a single center value from :func:`bin_centers`

    Optionally, if ``bin_edges`` are supplied, it also returns the fraction of each
    bin curve contained within its nominal redshift range via
    :func:`in_range_fraction_per_bin`.

    Args:
        z: One-dimensional redshift grid shared by all bins.
        bins: Mapping from bin index to bin curves evaluated on ``z``.
        center_method: Center definition ("mean", "median", "mode", or "pXX").
        decimal_places: If not None, round centers to this many decimal places.
        quantiles: Quantiles to compute per bin (fractions in [0, 1]).
        min_rel_height: Peak height threshold relative to the global maximum.
        bin_edges: Optional nominal edges for in-range fractions.

    Returns:
        Nested mapping with keys:
            - ``"centers"``: {bin_idx: center}
            - ``"peaks"``: {bin_idx: peak_flags_dict}
            - ``"per_bin"``: {bin_idx: {"moments": ..., "center": ...,
                "quantiles": ..., "peaks": ...}}
            - ``"in_range_fraction"``: {bin_idx: fraction} if ``bin_edges``
                is not None

    Raises:
        ValueError: If bins is empty.
        ValueError: If any bin has non-positive total weight.
        ValueError: If center_method is invalid.
        ValueError: If quantiles are outside [0, 1].
        ValueError: If bin_edges are malformed when provided.
    """
    indices = sorted(int(i) for i in bins.keys())
    if len(indices) == 0:
        raise ValueError("bins must not be empty.")

    z_arr = np.asarray(z, dtype=float)
    _ = validate_axis_and_weights(z_arr, bins[indices[0]])

    centers = bin_centers(z_arr, bins, method=center_method, decimal_places=decimal_places)
    peaks = peak_flags_per_bin(z_arr, bins, min_rel_height=min_rel_height)

    per_bin: dict[int, dict[str, Any]] = {}
    for i in indices:
        mom = bin_moments(z_arr, bins[i])
        qs = bin_quantiles(z_arr, bins[i], quantiles)

        tail_asymmetry: float | None = None
        if 0.16 in qs and 0.5 in qs and 0.84 in qs:
            left = float(qs[0.5] - qs[0.16])
            right = float(qs[0.84] - qs[0.5])
            tail_asymmetry = float(right / max(left, 1e-12))

        per_bin[i] = {
            "moments": mom,
            "center": float(centers[i]),
            "quantiles": qs,
            "peaks": peaks[i],
            "tail_asymmetry": tail_asymmetry,
        }

    out: dict[str, Any] = {
        "centers": centers,
        "peaks": peaks,
        "per_bin": per_bin,
    }

    if bin_edges is not None:
        out["in_range_fraction"] = in_range_fraction_per_bin(z_arr, bins, bin_edges)

        edges_info: dict[str, Any] = {}

        if isinstance(bin_edges, Mapping):
            # bin_edges is {bin_idx: (lo, hi)}
            widths_per_bin = {int(i): float(hi) - float(lo) for i, (lo, hi) in bin_edges.items()}
            widths = [widths_per_bin[i] for i in indices]  # ordered like bins
            edges_info["widths_per_bin"] = widths_per_bin
        else:
            # bin_edges is a 1D edge sequence [e0, e1, ..., eN]
            edges_arr = np.asarray(bin_edges, dtype=float)
            widths = _bin_widths(edges_arr)
            edges_info["widths"] = widths

        edges_info["width_summary"] = _width_summary(widths)
        edges_info["equidistant_score"] = _equidistant_score(widths)
        out["edges"] = edges_info

    return round_floats(out, decimal_places)


def comoving_density_per_bin(
    total_count_per_bin: Mapping[int, float],
    volume_per_bin: Mapping[int, float],
) -> dict[int, float]:
    """Compute per-bin comoving number densities from counts and volumes.

    Args:
        total_count_per_bin: Galaxy counts in each bin.
        volume_per_bin: Comoving volumes in (Mpc/h)^3.

    Returns:
        Per-bin comoving number densities in h^3/Mpc^3.

    Raises:
        ValueError: If bin indices differ or counts or volumes are invalid.
    """
    if set(total_count_per_bin) != set(volume_per_bin):
        raise ValueError("Counts and volumes must have matching bin indices.")

    out: dict[int, float] = {}

    for idx, count in total_count_per_bin.items():
        count = float(count)
        volume = float(volume_per_bin[idx])

        if not np.isfinite(count) or count < 0.0:
            raise ValueError(f"total_count_per_bin[{idx}] must be non-negative and finite.")

        if not np.isfinite(volume) or volume <= 0.0:
            raise ValueError(f"volume_per_bin[{idx}] must be positive and finite.")

        out[int(idx)] = count / volume

    return out


def population_stats(
    bins: Mapping[int, Any],
    metadata: Mapping[str, Any],
    *,
    fraction_mode: str | None = None,
    angular_density_total: float | None = None,
    survey_area_arcmin2: float | None = None,
    total_count_per_bin: Mapping[int, float] | None = None,
    volume_per_bin: Mapping[int, float] | None = None,
    comoving_density: float | Mapping[int, float] | None = None,
    decimal_places: int | None = None,
) -> dict[str, Any]:
    """Compute population statistics for tomographic bins.

    Population fractions are obtained from tomography metadata rather than
    individually normalized bin curves. Selecting a subset of bins does not
    renormalize their population fractions.

    Args:
        bins: Mapping from bin index to bin curve.
        metadata: Tomography metadata containing population fractions.
        fraction_mode: Population convention, either "parent" or "selected".
            Defaults to parent fractions when no angular density is supplied.
            Must be explicit when angular_density_total is supplied.
        angular_density_total: Total angular density in galaxies per arcmin^2.
        survey_area_arcmin2: Survey area in square arcminutes.
        total_count_per_bin: Galaxy counts per bin.
        volume_per_bin: Comoving volumes per bin in (Mpc/h)^3.
        comoving_density: Scalar or per-bin comoving density in h^3/Mpc^3.
            Mutually exclusive with counts and volumes.
        decimal_places: Optional rounding precision. None preserves precision.

    Returns:
        Population fractions and available angular densities, effective counts,
        comoving densities, galaxy counts, and comoving volumes.

    Raises:
        ValueError: If population metadata or physical quantities are invalid,
            or incompatible population inputs are supplied.
    """
    indices = sorted(int(i) for i in bins)

    if not indices:
        raise ValueError("bins must not be empty.")

    if angular_density_total is not None and fraction_mode is None:
        raise ValueError("angular_density_total requires an explicit fraction_mode.")

    if survey_area_arcmin2 is not None and angular_density_total is None:
        raise ValueError("survey_area_arcmin2 requires angular_density_total.")

    if fraction_mode is None:
        fraction_mode = "parent"

    fractions = galaxy_fraction_per_bin(
        metadata,
        fraction_mode=fraction_mode,
    )

    missing = set(indices) - set(fractions)

    if missing:
        raise ValueError(f"metadata frac_per_bin missing bin indices: {sorted(missing)}.")

    out: dict[str, Any] = {
        "fraction_mode": fraction_mode,
        "fractions": {i: fractions[i] for i in indices},
    }

    if comoving_density is not None:
        if total_count_per_bin is not None or volume_per_bin is not None:
            raise ValueError("comoving_density cannot be combined with counts and volumes.")

        if isinstance(comoving_density, Mapping):
            missing = set(indices) - set(comoving_density)

            if missing:
                raise ValueError(f"comoving_density missing bin indices: {sorted(missing)}.")

            densities = {i: float(comoving_density[i]) for i in indices}
        else:
            densities = {i: float(comoving_density) for i in indices}

        if any(not np.isfinite(value) or value < 0.0 for value in densities.values()):
            raise ValueError("Comoving densities must be non-negative and finite.")

        out["comoving_density_per_bin"] = densities

    if total_count_per_bin is not None or volume_per_bin is not None:
        if total_count_per_bin is None or volume_per_bin is None:
            raise ValueError("total_count_per_bin and volume_per_bin must be provided together.")

        missing = set(indices) - set(total_count_per_bin)

        if missing:
            raise ValueError(f"total_count_per_bin missing bin indices: {sorted(missing)}.")

        missing = set(indices) - set(volume_per_bin)

        if missing:
            raise ValueError(f"volume_per_bin missing bin indices: {sorted(missing)}.")

        counts = {i: float(total_count_per_bin[i]) for i in indices}
        volumes = {i: float(volume_per_bin[i]) for i in indices}

        out["total_count_per_bin"] = counts
        out["volume_per_bin"] = volumes
        out["comoving_density_per_bin"] = comoving_density_per_bin(counts, volumes)

    if angular_density_total is not None:
        densities = angular_density_per_bin(
            metadata,
            angular_density_total,
            fraction_mode=fraction_mode,
        )

        densities = {i: densities[i] for i in indices}

        out["angular_density_total"] = float(angular_density_total)
        out["angular_density_per_bin"] = densities

        if survey_area_arcmin2 is not None:
            out["survey_area_arcmin2"] = float(survey_area_arcmin2)
            out["angular_count_per_bin"] = angular_count_per_bin(
                densities,
                survey_area_arcmin2,
            )

    return round_floats(out, decimal_places)


def parent_stats(
    z: Any,
    nz: Any,
    *,
    decimal_places: int | None = 2,
    quantiles: Sequence[float] = (0.16, 0.50, 0.84),
    min_rel_height: float = 0.1,
) -> dict[str, Any]:
    """Compute shape statistics for the parent redshift distribution.

    This function summarizes the shape of the parent n(z), independently of
    its tomographic binning. The distribution is treated as a nonnegative
    weight function and does not need to be normalized.

    The returned statistics include moments, weighted quantiles, and peak
    diagnostics. All quantities are computed directly from the supplied
    parent distribution rather than reconstructed from tomographic bins.

    Args:
        z: One-dimensional redshift grid.
        nz: Parent redshift distribution evaluated on ``z``.
        decimal_places: Number of decimal places used to round returned
            statistics. If None, return full-precision values.
        quantiles: Quantiles to compute, expressed as fractions in [0, 1].
        min_rel_height: Minimum relative peak height used to identify
            significant local maxima.

    Returns:
        Dictionary containing the following statistics:

        - ``"moments"``: Mean, median, mode, standard deviation, skewness,
          excess kurtosis, interquartile range, and central 68% interval width.
        - ``"quantiles"``: Mapping from requested quantiles to redshift values.
        - ``"peaks"``: Global mode, mode height, number of significant peaks,
          and second-highest peak ratio.

    Raises:
        ValueError: If the redshift grid or distribution is invalid, the
            total weight is not positive, or a requested quantile is
            outside [0, 1].
    """
    out = {
        "moments": bin_moments(z, nz),
        "quantiles": bin_quantiles(z, nz, quantiles),
        "peaks": peak_flags(z, nz, min_rel_height=min_rel_height),
    }
    return round_floats(out, decimal_places)
