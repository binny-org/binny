"""Galaxy geometry and Gaussian PSF size conversions."""

from __future__ import annotations

import numpy as np

from binny.utils.types import Arrayish, FloatArray

__all__ = [
    "axis_ratio_to_ellipticity",
    "circularized_to_semi_major_hlr",
    "semi_major_to_circularized_hlr",
    "ellipticity_to_axis_ratio",
    "fwhm_to_hlr",
    "hlr_to_fwhm",
]


def ellipticity_to_axis_ratio(ellipticity: Arrayish) -> FloatArray:
    """Converts ellipticity amplitudes to minor-to-major axis ratios.

    The ellipticity convention is e = (a - b) / (a + b), where a and b
    are the semi-major and semi-minor axes, respectively. The corresponding
    axis ratio is q = b / a = (1 - e) / (1 + e).

    Args:
        ellipticity: Scalar or array of intrinsic ellipticity amplitudes
            in the interval [0, 1).

    Returns:
        Axis ratios with the same shape as the input.

    Raises:
        ValueError: If any ellipticity is nonfinite or outside [0, 1).
    """
    e = np.asarray(ellipticity, dtype=float)

    if np.any(~np.isfinite(e)) or np.any((e < 0) | (e >= 1)):
        raise ValueError("ellipticity must be finite and in [0, 1)")

    return np.asarray((1.0 - e) / (1.0 + e))


def axis_ratio_to_ellipticity(axis_ratio: Arrayish) -> FloatArray:
    """Converts minor-to-major axis ratios to ellipticity amplitudes.

    The axis ratio is q = b / a, where a and b are the semi-major and
    semi-minor axes, respectively. The corresponding ellipticity amplitude
    is e = (1 - q) / (1 + q).

    Args:
        axis_ratio: Scalar or array of axis ratios in the interval (0, 1].

    Returns:
        Ellipticity amplitudes with the same shape as the input.

    Raises:
        ValueError: If any axis ratio is nonfinite or outside (0, 1].
    """
    q = np.asarray(axis_ratio, dtype=float)

    if np.any(~np.isfinite(q)) or np.any((q <= 0) | (q > 1)):
        raise ValueError("axis_ratio must be finite and in (0, 1]")

    return np.asarray((1.0 - q) / (1.0 + q))


def fwhm_to_hlr(fwhm: Arrayish) -> FloatArray:
    """Converts circular Gaussian FWHM values to half-light radii.

    For a circular two-dimensional Gaussian profile, the half-light
    radius is half the full width at half maximum. This relation does
    not generally hold for non-Gaussian profiles.

    Args:
        fwhm: Scalar or array of nonnegative full widths at half maximum
            in arbitrary angular units.

    Returns:
        Half-light radii in the same units and shape as the input.

    Raises:
        ValueError: If any FWHM is negative or nonfinite.
    """
    fwhm = np.asarray(fwhm, dtype=float)

    if np.any(~np.isfinite(fwhm)) or np.any(fwhm < 0):
        raise ValueError("fwhm must be finite and nonnegative")

    return np.asarray(0.5 * fwhm)


def hlr_to_fwhm(hlr: Arrayish) -> FloatArray:
    """Converts circular Gaussian half-light radii to FWHM values.

    For a circular two-dimensional Gaussian profile, the full width
    at half maximum is twice the half-light radius. This relation does
    not generally hold for non-Gaussian profiles.

    Args:
        hlr: Scalar or array of nonnegative half-light radii in arbitrary
            angular units.

    Returns:
        Full widths at half maximum in the same units and shape as the input.

    Raises:
        ValueError: If any half-light radius is negative or nonfinite,
            or if the converted FWHM exceeds the floating-point range.
    """
    hlr = np.asarray(hlr, dtype=float)

    if np.any(~np.isfinite(hlr)) or np.any(hlr < 0):
        raise ValueError("hlr must be finite and nonnegative")

    if np.any(hlr > np.finfo(float).max / 2.0):
        raise ValueError("converted fwhm exceeds the floating-point range")

    return np.asarray(2.0 * hlr)


def semi_major_to_circularized_hlr(
    semi_major_hlr: Arrayish,
    axis_ratio: Arrayish,
) -> FloatArray:
    """Convert a semi-major half-light radius to an equivalent-area radius.

    Args:
        semi_major_hlr: Finite, nonnegative semi-major half-light radius.
        axis_ratio: Minor-to-major axis ratio in (0, 1].
            Must be broadcast-compatible with the radius.

    Returns:
        Circularized half-light radius in the original size units.

    Raises:
        ValueError: If inputs are invalid or cannot be broadcast together.
    """
    radius = np.asarray(semi_major_hlr, dtype=float)
    q = np.asarray(axis_ratio, dtype=float)

    if np.any(~np.isfinite(radius)) or np.any(radius < 0):
        raise ValueError("semi_major_hlr must be finite and nonnegative")
    if np.any(~np.isfinite(q)) or np.any((q <= 0) | (q > 1)):
        raise ValueError("axis_ratio must be finite and in (0, 1]")

    return np.asarray(radius * np.sqrt(q))


def circularized_to_semi_major_hlr(
    circularized_hlr: Arrayish,
    axis_ratio: Arrayish,
) -> FloatArray:
    """Convert an equivalent-area radius to a semi-major half-light radius.

    Args:
        circularized_hlr: Finite, nonnegative circularized half-light radius.
        axis_ratio: Minor-to-major axis ratio in (0, 1].
            Must be broadcast-compatible with the radius.

    Returns:
        Semi-major half-light radius in the original size units.

    Raises:
        ValueError: If inputs are invalid, cannot be broadcast together,
            or the converted radius exceeds the floating-point range.
    """
    radius = np.asarray(circularized_hlr, dtype=float)
    q = np.asarray(axis_ratio, dtype=float)

    if np.any(~np.isfinite(radius)) or np.any(radius < 0):
        raise ValueError("circularized_hlr must be finite and nonnegative")
    if np.any(~np.isfinite(q)) or np.any((q <= 0) | (q > 1)):
        raise ValueError("axis_ratio must be finite and in (0, 1]")

    with np.errstate(over="ignore"):
        result = radius / np.sqrt(q)

    if np.any(~np.isfinite(result)):
        raise ValueError("converted radius exceeds the floating-point range")

    return np.asarray(result)
