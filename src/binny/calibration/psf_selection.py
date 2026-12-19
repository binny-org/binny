"""Calibration tools for PSF-selected galaxy redshift distributions.

This module provides utilities for modelling how survey depth and image
quality change the effective source sample used in weak-lensing forecasts.

The main goal is to derive empirical redshift distributions and galaxy
number densities from mock or simulated catalogs after applying both:

- a magnitude-limit selection;
- a PSF-dependent shear-selection weight.

These routines are intended for forecasting studies where changes in the PSF
or limiting magnitude need to be propagated into source redshift distributions,
tomographic samples, and selection-weighted galaxy densities.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from scipy.special import expit

from binny.surveys.sky import deg2_to_arcmin2
from binny.utils.geometry import ellipticity_to_axis_ratio, fwhm_to_hlr
from binny.utils.types import Arrayish, FloatArray, PSFSizeKind

__all__ = [
    "resolution_factor",
    "shear_selection_weight",
    "weighted_nz_from_mock",
    "selected_number_density_from_mock",
    "calibrate_psf_depth_from_mock",
]


SelectionKind = Literal["hard", "sigmoid"]


def resolution_factor(
    r_gal: Arrayish,
    r_psf: float,
    *,
    ellipticity: Arrayish = 0.0,
    psf_size_kind: PSFSizeKind = "hlr",
) -> FloatArray:
    """Compute galaxy resolution relative to a circular Gaussian PSF.

    The galaxy is modelled as an elliptical Gaussian. Resolution is
    defined as the ratio of the intrinsic galaxy second-moment trace
    to the second-moment trace after PSF convolution.

    Args:
        r_gal: Intrinsic semi-major half-light radii of galaxies.
        r_psf: Circular Gaussian PSF size in the same units as
            ``r_gal``.
        ellipticity: Galaxy ellipticity defined as (a - b) / (a + b),
            where a and b are the semi-major and semi-minor axes.
            Either a scalar or an array matching the galaxy sizes.
        psf_size_kind: PSF size convention, either half-light radius
            ("hlr") or full width at half maximum ("fwhm").

    Returns:
        Galaxy resolution factors between zero and one, with the
        same shape as ``r_gal``.

    Raises:
        ValueError: If sizes are negative or nonfinite, ellipticity
            is outside [0, 1), array shapes are incompatible, the
            PSF size convention is unsupported, or both galaxy and
            PSF sizes are zero.
    """
    if not np.isfinite(r_psf) or r_psf < 0:
        raise ValueError("r_psf must be >= 0 and finite")

    if psf_size_kind == "fwhm":
        r_psf = float(fwhm_to_hlr(r_psf))
    elif psf_size_kind != "hlr":
        raise ValueError("psf_size_kind must be 'hlr' or 'fwhm'")

    r_gal = np.asarray(r_gal, dtype=float)
    ellipticity = np.asarray(ellipticity, dtype=float)

    if np.any(~np.isfinite(r_gal)) or np.any(r_gal < 0):
        raise ValueError("r_gal must be finite and nonnegative")

    if ellipticity.ndim != 0 and ellipticity.shape != r_gal.shape:
        raise ValueError("ellipticity must be scalar or match r_gal shape")

    q = ellipticity_to_axis_ratio(ellipticity)

    scale = np.maximum(r_gal, r_psf)

    if np.any(scale == 0):
        raise ValueError("galaxy and PSF sizes cannot both be zero")

    t_gal = (r_gal / scale) ** 2 * (1.0 + q**2)
    t_psf = 2.0 * (r_psf / scale) ** 2

    return np.asarray(t_gal / (t_gal + t_psf))


def shear_selection_weight(
    r_gal: Arrayish,
    *,
    r_psf: float,
    r_min: float = 0.3,
    kind: SelectionKind = "sigmoid",
    width: float = 0.05,
    ellipticity: Arrayish = 0.0,
    psf_size_kind: PSFSizeKind = "hlr",
) -> FloatArray:
    """Compute PSF-dependent shear-selection weights.

    Selection weights describe whether galaxies remain usable for
    shear measurements after accounting for PSF resolution. Selection
    can use a hard threshold or a smooth sigmoid transition.

    Args:
        r_gal: Intrinsic semi-major half-light radii of galaxies.
        r_psf: Circular Gaussian PSF size in the same units as
            ``r_gal``.
        r_min: Minimum resolution factor required for shear selection.
        kind: Selection model, either "hard" or "sigmoid".
        width: Positive, finite width of the sigmoid transition.
        ellipticity: Galaxy ellipticity defined as (a - b) / (a + b).
            Either a scalar or an array matching the galaxy sizes.
        psf_size_kind: PSF size convention, either "hlr" or "fwhm".

    Returns:
        Shear-selection weights between zero and one, with the
        same shape as ``r_gal``.

    Raises:
        ValueError: If the resolution threshold, selection model,
            sigmoid width, galaxy geometry or PSF size is invalid.
    """
    if not 0 <= r_min <= 1:
        raise ValueError("r_min must be between 0 and 1")

    resolution = resolution_factor(
        r_gal,
        r_psf,
        ellipticity=ellipticity,
        psf_size_kind=psf_size_kind,
    )

    if kind == "hard":
        return np.asarray(resolution >= float(r_min), dtype=float)

    if kind == "sigmoid":
        if not np.isfinite(width) or width <= 0:
            raise ValueError("width must be > 0 and finite for sigmoid selection")

        with np.errstate(over="ignore"):
            x = (resolution - float(r_min)) / float(width)

        return np.asarray(expit(x))

    raise ValueError("kind must be 'hard' or 'sigmoid'")


def _catalog_ellipticity(
    r_gal: FloatArray,
    ellipticity: Arrayish,
) -> FloatArray:
    """Prepare galaxy ellipticities with the same shape as galaxy sizes.

    Args:
        r_gal: Galaxy half-light radii.
        ellipticity: Scalar or object-level galaxy ellipticities.

    Returns:
        Ellipticity array aligned with galaxy sizes.

    Raises:
        ValueError: If ellipticity has an incompatible shape or an
            invalid scalar value.
    """
    e = np.asarray(ellipticity, dtype=float)

    if e.ndim == 0:
        ellipticity_to_axis_ratio(e)
        return np.full(r_gal.shape, float(e))

    if e.shape != r_gal.shape:
        raise ValueError("ellipticity must be scalar or match r_gal shape")

    return e


def _valid_catalog_geometry(
    r_gal: FloatArray,
    ellipticity: FloatArray,
    r_psf: float,
) -> np.ndarray:
    """Identify catalog entries with valid galaxy geometry.

    Args:
        r_gal: Intrinsic semi-major galaxy half-light radii.
        ellipticity: Object-level galaxy ellipticities.
        r_psf: Circular Gaussian PSF size.

    Returns:
        Boolean mask identifying valid galaxy geometry.
    """
    valid = (
        np.isfinite(r_gal)
        & (r_gal >= 0)
        & np.isfinite(ellipticity)
        & (ellipticity >= 0)
        & (ellipticity < 1)
    )

    if r_psf == 0:
        valid &= r_gal > 0

    return valid


def weighted_nz_from_mock(
    z_true: np.ndarray,
    mag: np.ndarray,
    r_gal: np.ndarray,
    *,
    maglim: float,
    r_psf: float,
    z_edges: np.ndarray,
    r_min: float = 0.3,
    selection_kind: SelectionKind = "sigmoid",
    width: float = 0.05,
    normalize: bool = True,
    ellipticity: Arrayish = 0.0,
    psf_size_kind: PSFSizeKind = "hlr",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Build a PSF-selected redshift distribution from a mock catalog.

    This function estimates the source redshift distribution after applying
    a magnitude limit and a PSF-dependent shear-selection weight. It returns
    the selected redshifts, redshift-bin centers, weighted distribution, and
    selection weights.

    Only galaxies with finite, nonnegative redshifts within the supplied
    redshift-bin edges are included. Both outer boundaries are inclusive.
    Invalid catalog entries are excluded.

    Args:
        z_true: True galaxy redshifts from the mock catalog.
        mag: Apparent magnitudes of the same galaxies.
        r_gal: Intrinsic semi-major half-light radii of galaxies.
        maglim: Limiting magnitude used to define the source sample.
        r_psf: Circular Gaussian PSF size in the same units as ``r_gal``.
        z_edges: Finite, strictly increasing redshift-bin edges defining
            the support of the selected population.
        r_min: Minimum resolution factor required for shear selection.
        selection_kind: Selection model used to convert resolution into weights.
        width: Width of the sigmoid transition for smooth selection.
        normalize: If True, return a piecewise-constant probability density
            normalized using the bin widths. If False, return weighted counts.
            Distributions with zero total weight remain zero.
        ellipticity: Scalar or object-level galaxy ellipticities,
            defined as (a - b) / (a + b).
        psf_size_kind: PSF size convention, either "hlr" or "fwhm".

    Returns:
        Tuple containing selected redshifts, redshift-bin centers, the weighted
        redshift distribution, and selection weights.

    Raises:
        ValueError: If catalog arrays or ellipticity have incompatible shapes.
        ValueError: If scalar ellipticity, PSF size, PSF size convention,
            or selection parameters are invalid.
        ValueError: If ``z_edges`` is not one-dimensional, contains fewer
            than two edges, or is not finite and strictly increasing.
        ValueError: If ``maglim`` is not finite.
    """
    z_true = np.asarray(z_true, dtype=float)
    mag = np.asarray(mag, dtype=float)
    r_gal = np.asarray(r_gal, dtype=float)
    z_edges = np.asarray(z_edges, dtype=float)

    if z_true.shape != mag.shape or z_true.shape != r_gal.shape:
        raise ValueError("z_true, mag, and r_gal must have matching shapes")
    if z_edges.ndim != 1 or z_edges.size < 2:
        raise ValueError("z_edges must be a one-dimensional array with at least two edges")
    if np.any(~np.isfinite(z_edges)) or np.any(np.diff(z_edges) <= 0):
        raise ValueError("z_edges must be finite and strictly increasing")
    if not np.isfinite(maglim):
        raise ValueError("maglim must be finite")

    e = _catalog_ellipticity(r_gal, ellipticity)
    valid = np.isfinite(z_true) & np.isfinite(mag) & _valid_catalog_geometry(r_gal, e, r_psf)
    selected = (
        valid
        & (z_true >= 0)
        & (z_true >= z_edges[0])
        & (z_true <= z_edges[-1])
        & (mag <= float(maglim))
    )

    weights = shear_selection_weight(
        r_gal[selected],
        r_psf=r_psf,
        ellipticity=e[selected],
        psf_size_kind=psf_size_kind,
        r_min=r_min,
        kind=selection_kind,
        width=width,
    )

    nz, _ = np.histogram(
        z_true[selected],
        bins=z_edges,
        weights=weights,
    )

    z_mid = 0.5 * (z_edges[:-1] + z_edges[1:])
    nz = nz.astype(float)

    if normalize:
        total_weight = np.sum(nz)
        if total_weight > 0:
            nz = (nz / total_weight) / np.diff(z_edges)

    return z_true[selected], z_mid, nz, weights


def selected_number_density_from_mock(
    mag: np.ndarray,
    r_gal: np.ndarray,
    *,
    maglim: float,
    r_psf: float,
    area_deg2: float,
    r_min: float = 0.3,
    selection_kind: SelectionKind = "hard",
    width: float = 0.05,
    ellipticity: Arrayish = 0.0,
    psf_size_kind: PSFSizeKind = "hlr",
) -> float:
    """Estimates the PSF-selected galaxy density from a mock catalog.

    This function computes the selection-weighted source density after applying
    a magnitude limit and a PSF-dependent shear-selection weight. It does not
    include shape measurement noise and is therefore distinct from the
    noise-equivalent weak-lensing effective number density.

    This calculation does not impose a redshift selection. For densities
    associated with a calibrated redshift distribution, use
    ``calibrate_psf_depth_from_mock``.

    Args:
        mag: Apparent magnitudes from the mock catalog.
        r_gal: Intrinsic semi-major half-light radii of galaxies.
        maglim: Limiting magnitude used to define the source sample.
        r_psf: Circular Gaussian PSF size in the same units as ``r_gal``.
        area_deg2: Survey or mock area in square degrees.
        r_min: Minimum resolution factor required for shear selection.
        selection_kind: Selection model used to convert resolution into weights.
        width: Width of the sigmoid transition for smooth selection.
        ellipticity: Scalar or object-level galaxy ellipticities,
            defined as (a - b) / (a + b).
        psf_size_kind: PSF size convention, either "hlr" or "fwhm".

    Returns:
        Weighted galaxy number density in galaxies per arcmin².

    Raises:
        ValueError: If catalog arrays or ellipticity have incompatible shapes.
        ValueError: If scalar ellipticity, PSF size, PSF size convention,
            or selection parameters are invalid.
        ValueError: If ``area_deg2`` is not finite and positive.
        ValueError: If ``maglim`` is not finite.
    """
    mag = np.asarray(mag, dtype=float)
    r_gal = np.asarray(r_gal, dtype=float)

    if mag.shape != r_gal.shape:
        raise ValueError("mag and r_gal must have matching shapes")
    if not np.isfinite(area_deg2) or area_deg2 <= 0:
        raise ValueError("area_deg2 must be > 0 and finite")

    e = _catalog_ellipticity(r_gal, ellipticity)
    if not np.isfinite(maglim):
        raise ValueError("maglim must be finite")

    valid = np.isfinite(mag) & _valid_catalog_geometry(r_gal, e, r_psf)
    selected = valid & (mag <= float(maglim))

    weights = shear_selection_weight(
        r_gal[selected],
        r_psf=r_psf,
        ellipticity=e[selected],
        psf_size_kind=psf_size_kind,
        r_min=r_min,
        kind=selection_kind,
        width=width,
    )

    area_arcmin2 = deg2_to_arcmin2(area_deg2)
    return float(np.sum(weights) / area_arcmin2)


def calibrate_psf_depth_from_mock(
    z_true: np.ndarray,
    mag: np.ndarray,
    r_gal: np.ndarray,
    *,
    maglims: np.ndarray,
    r_psf_values: np.ndarray,
    area_deg2: float,
    z_edges: np.ndarray,
    r_min: float = 0.3,
    selection_kind: SelectionKind = "sigmoid",
    width: float = 0.05,
    normalize_nz: bool = True,
    ellipticity: Arrayish = 0.0,
    psf_size_kind: PSFSizeKind = "hlr",
) -> dict[str, Any]:
    """
    Calibrate source redshift distributions versus survey depth and PSF size.

    This routine evaluates how the source redshift distribution and
    selection-weighted galaxy number density change across a grid of
    limiting magnitudes and PSF sizes. It is intended for forecasting studies
    that compare baseline and as-built survey scenarios.

    Each redshift distribution and its associated number density are
    calculated from the same population and selection weights within
    the supplied redshift support.

    Args:
        z_true: True galaxy redshifts from the mock catalog.
        mag: Apparent magnitudes of the same galaxies.
        r_gal: Intrinsic semi-major half-light radii of galaxies.
        maglims: Nonempty one-dimensional array of finite limiting magnitudes.
        r_psf_values: Nonempty one-dimensional array of finite,
            nonnegative circular Gaussian PSF sizes.
        area_deg2: Survey or mock area in square degrees.
        z_edges: Finite, strictly increasing redshift-bin edges defining
            the support of each selected population.
        r_min: Minimum resolution factor required for shear selection.
        selection_kind: Selection model used to convert resolution into weights.
        width: Width of the sigmoid transition for smooth selection.
        normalize_nz: If True, return piecewise-constant probability
            densities normalized using the bin widths. If False, return
            weighted counts. Distributions with zero total weight remain zero.
        ellipticity: Scalar or object-level galaxy ellipticities,
            defined as (a - b) / (a + b).
        psf_size_kind: PSF size convention, either "hlr" or "fwhm".

    Returns:
        Dictionary containing the calibration grid, redshift distributions,
        and selection-weighted galaxy densities. The PSF size convention
        is recorded in ``psf_size_kind``, and the returned PSF sizes
        retain the input convention.

    Raises:
        ValueError: If catalog arrays or ellipticity have incompatible shapes.
        ValueError: If scalar ellipticity, PSF size, PSF size convention,
            or selection parameters are invalid.
        ValueError: If ``area_deg2`` is not finite and positive.
        ValueError: If either calibration grid axis is empty, invalid,
            or not one-dimensional.
        ValueError: If ``z_edges`` is not one-dimensional, contains fewer
            than two edges, or is not finite and strictly increasing.
    """
    z_true = np.asarray(z_true, dtype=float)
    mag = np.asarray(mag, dtype=float)
    r_gal = np.asarray(r_gal, dtype=float)
    maglims = np.asarray(maglims, dtype=float)
    r_psf_values = np.asarray(r_psf_values, dtype=float)
    z_edges = np.asarray(z_edges, dtype=float)

    if z_true.shape != mag.shape or z_true.shape != r_gal.shape:
        raise ValueError("z_true, mag, and r_gal must have matching shapes")
    if not np.isfinite(area_deg2) or area_deg2 <= 0:
        raise ValueError("area_deg2 must be > 0 and finite")

    if maglims.ndim != 1 or maglims.size == 0:
        raise ValueError("maglims must be a nonempty one-dimensional array")
    if np.any(~np.isfinite(maglims)):
        raise ValueError("maglims must be finite")

    if r_psf_values.ndim != 1 or r_psf_values.size == 0:
        raise ValueError("r_psf_values must be a nonempty one-dimensional array")
    if np.any(~np.isfinite(r_psf_values)) or np.any(r_psf_values < 0):
        raise ValueError("r_psf_values must be finite and nonnegative")

    e = _catalog_ellipticity(r_gal, ellipticity)

    results: list[dict[str, Any]] = []

    for maglim in maglims:
        for r_psf in r_psf_values:
            z, z_mid, nz, weights = weighted_nz_from_mock(
                z_true=z_true,
                mag=mag,
                r_gal=r_gal,
                maglim=float(maglim),
                r_psf=float(r_psf),
                ellipticity=e,
                psf_size_kind=psf_size_kind,
                z_edges=z_edges,
                r_min=r_min,
                selection_kind=selection_kind,
                width=width,
                normalize=normalize_nz,
            )

            selected_density = float(np.sum(weights) / deg2_to_arcmin2(area_deg2))

            results.append(
                {
                    "maglim": float(maglim),
                    "r_psf": float(r_psf),
                    "z": z,
                    "z_mid": z_mid,
                    "nz": nz,
                    "weights": weights,
                    "n_selected_arcmin2": selected_density,
                }
            )

    return {
        "ok": True,
        "model": "psf_depth_selection_from_mock",
        "selection": {
            "kind": selection_kind,
            "r_min": float(r_min),
            "width": float(width),
        },
        "area_deg2": float(area_deg2),
        "z_edges": z_edges,
        "maglims": maglims,
        "r_psf_values": r_psf_values,
        "psf_size_kind": psf_size_kind,
        "results": results,
    }
