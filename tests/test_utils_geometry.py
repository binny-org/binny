"""Tests for galaxy geometry and Gaussian PSF size conversions."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from binny.utils import (
    axis_ratio_to_ellipticity,
    circularized_to_semi_major_hlr,
    ellipticity_to_axis_ratio,
    fwhm_to_hlr,
    hlr_to_fwhm,
    semi_major_to_circularized_hlr,
)
from binny.utils.types import Arrayish, FloatArray


def test_ellipticity_to_axis_ratio_analytical() -> None:
    """Tests that ellipticity amplitudes give the expected axis ratios."""
    ellipticity = np.array([0.0, 0.2, 0.5, 0.8])
    expected = np.array([1.0, 2.0 / 3.0, 1.0 / 3.0, 1.0 / 9.0])

    np.testing.assert_allclose(
        ellipticity_to_axis_ratio(ellipticity),
        expected,
    )


def test_axis_ratio_to_ellipticity_analytical() -> None:
    """Tests that axis ratios give the expected ellipticity amplitudes."""
    axis_ratio = np.array([1.0, 0.5, 0.25])
    expected = np.array([0.0, 1.0 / 3.0, 0.6])

    np.testing.assert_allclose(
        axis_ratio_to_ellipticity(axis_ratio),
        expected,
    )


def test_ellipticity_axis_ratio_roundtrip() -> None:
    """Tests that ellipticity amplitudes survive a round-trip conversion."""
    ellipticity = np.linspace(0.0, 0.99, 100)
    recovered = axis_ratio_to_ellipticity(ellipticity_to_axis_ratio(ellipticity))

    np.testing.assert_allclose(recovered, ellipticity, atol=1e-15)


def test_axis_ratio_ellipticity_roundtrip() -> None:
    """Tests that axis ratios survive a round-trip conversion."""
    axis_ratio = np.linspace(0.01, 1.0, 100)
    recovered = ellipticity_to_axis_ratio(axis_ratio_to_ellipticity(axis_ratio))

    np.testing.assert_allclose(recovered, axis_ratio, atol=1e-15)


def test_axis_ratio_decreases_with_ellipticity() -> None:
    """Tests that axis ratios decrease with increasing ellipticity."""
    ellipticity = np.linspace(0.0, 0.99, 100)

    assert np.all(np.diff(ellipticity_to_axis_ratio(ellipticity)) < 0)


@pytest.mark.parametrize("ellipticity", [-0.1, 1.0, 1.1, np.nan, np.inf, -np.inf])
def test_ellipticity_to_axis_ratio_rejects_invalid_values(
    ellipticity: float,
) -> None:
    """Tests that invalid ellipticity amplitudes are rejected."""
    with pytest.raises(ValueError, match="ellipticity must be"):
        ellipticity_to_axis_ratio(ellipticity)


@pytest.mark.parametrize("axis_ratio", [-0.1, 0.0, 1.1, np.nan, np.inf, -np.inf])
def test_axis_ratio_to_ellipticity_rejects_invalid_values(
    axis_ratio: float,
) -> None:
    """Tests that invalid axis ratios are rejected."""
    with pytest.raises(ValueError, match="axis_ratio must be"):
        axis_ratio_to_ellipticity(axis_ratio)


def test_fwhm_to_hlr_analytical() -> None:
    """Tests that Gaussian half-light radii equal half the FWHM."""
    fwhm = np.array([0.0, 0.4, 0.8, 1.2])

    np.testing.assert_allclose(
        fwhm_to_hlr(fwhm),
        np.array([0.0, 0.2, 0.4, 0.6]),
    )


def test_hlr_to_fwhm_analytical() -> None:
    """Tests that Gaussian FWHM values equal twice the half-light radii."""
    hlr = np.array([0.0, 0.2, 0.4, 0.6])

    np.testing.assert_allclose(
        hlr_to_fwhm(hlr),
        np.array([0.0, 0.4, 0.8, 1.2]),
    )


def test_gaussian_size_roundtrip() -> None:
    """Tests that Gaussian size conversions are mutually inverse."""
    sizes = np.geomspace(1e-6, 1e6, 100)

    np.testing.assert_allclose(
        hlr_to_fwhm(fwhm_to_hlr(sizes)),
        sizes,
    )
    np.testing.assert_allclose(
        fwhm_to_hlr(hlr_to_fwhm(sizes)),
        sizes,
    )


@pytest.mark.parametrize("size", [-0.1, np.nan, np.inf, -np.inf])
def test_fwhm_to_hlr_rejects_invalid_sizes(size: float) -> None:
    """Tests that invalid FWHM values are rejected."""
    with pytest.raises(ValueError, match="fwhm must be"):
        fwhm_to_hlr(size)


@pytest.mark.parametrize("size", [-0.1, np.nan, np.inf, -np.inf])
def test_hlr_to_fwhm_rejects_invalid_sizes(size: float) -> None:
    """Tests that invalid half-light radii are rejected."""
    with pytest.raises(ValueError, match="hlr must be"):
        hlr_to_fwhm(size)


def test_hlr_to_fwhm_rejects_overflow() -> None:
    """Tests that unrepresentable converted FWHM values are rejected."""
    with pytest.raises(ValueError, match="floating-point range"):
        hlr_to_fwhm(np.finfo(float).max)


@pytest.mark.parametrize(
    "conversion",
    [
        ellipticity_to_axis_ratio,
        axis_ratio_to_ellipticity,
        fwhm_to_hlr,
        hlr_to_fwhm,
    ],
)
def test_geometry_preserves_input_shape(conversion: Callable[[Arrayish], FloatArray]) -> None:
    """Tests that geometry conversions preserve scalar and array shapes."""
    scalar = 0.5
    vector = np.full(5, 0.5)
    matrix = np.full((3, 4), 0.5)

    assert conversion(scalar).shape == ()
    assert conversion(vector).shape == (5,)
    assert conversion(matrix).shape == (3, 4)


@pytest.mark.parametrize(
    "conversion",
    [
        ellipticity_to_axis_ratio,
        axis_ratio_to_ellipticity,
        fwhm_to_hlr,
        hlr_to_fwhm,
    ],
)
def test_geometry_accepts_empty_arrays(conversion: Callable[[Arrayish], FloatArray]) -> None:
    """Tests that geometry conversions support empty arrays."""
    assert conversion(np.array([])).size == 0


def test_circularized_hlr_preserves_area() -> None:
    """Tests that circularization preserves the area of the half-light ellipse."""
    a = np.array([0.1, 0.5, 1.0, 2.0])
    q = np.array([1.0, 0.8, 0.5, 0.1])
    b = a * q

    radius = semi_major_to_circularized_hlr(a, q)

    np.testing.assert_allclose(np.pi * radius**2, np.pi * a * b)


def test_circularized_hlr_round_trip() -> None:
    """Tests that both half-light radius conversions are mutually inverse."""
    a = np.geomspace(0.01, 10.0, 100)
    q = np.linspace(0.01, 1.0, 100)

    radius = semi_major_to_circularized_hlr(a, q)
    recovered = circularized_to_semi_major_hlr(radius, q)

    np.testing.assert_allclose(recovered, a)


@pytest.mark.parametrize(
    "conversion",
    [semi_major_to_circularized_hlr, circularized_to_semi_major_hlr],
)
def test_hlr_conversion_circular_limit(
    conversion: Callable[[Arrayish, Arrayish], FloatArray],
) -> None:
    """Tests that circular galaxies retain their original half-light radii."""
    radius = np.array([0.0, 0.1, 0.5, 1.0])

    np.testing.assert_array_equal(conversion(radius, 1.0), radius)


@pytest.mark.parametrize(
    "conversion",
    [semi_major_to_circularized_hlr, circularized_to_semi_major_hlr],
)
@pytest.mark.parametrize("radius", [-1.0, np.nan, np.inf, -np.inf])
def test_hlr_conversion_invalid_radius(
    conversion: Callable[[Arrayish, Arrayish], FloatArray],
    radius: float,
) -> None:
    """Tests that invalid half-light radii are rejected."""
    with pytest.raises(ValueError, match="must be finite and nonnegative"):
        conversion(radius, 0.5)


@pytest.mark.parametrize(
    "conversion",
    [semi_major_to_circularized_hlr, circularized_to_semi_major_hlr],
)
@pytest.mark.parametrize("q", [-0.1, 0.0, 1.1, np.nan, np.inf])
def test_hlr_conversion_invalid_axis_ratio(
    conversion: Callable[[Arrayish, Arrayish], FloatArray],
    q: float,
) -> None:
    """Tests that invalid axis ratios are rejected."""
    with pytest.raises(ValueError, match="axis_ratio"):
        conversion(1.0, q)


@pytest.mark.parametrize(
    "conversion",
    [semi_major_to_circularized_hlr, circularized_to_semi_major_hlr],
)
def test_hlr_conversion_broadcasting(
    conversion: Callable[[Arrayish, Arrayish], FloatArray],
) -> None:
    """Tests that compatible radius and axis-ratio arrays are broadcast."""
    radius = np.ones((3, 1))
    q = np.array([0.25, 0.5, 0.75, 1.0])

    assert conversion(radius, q).shape == (3, 4)


@pytest.mark.parametrize(
    "conversion",
    [semi_major_to_circularized_hlr, circularized_to_semi_major_hlr],
)
def test_hlr_conversion_incompatible_shapes(
    conversion: Callable[[Arrayish, Arrayish], FloatArray],
) -> None:
    """Tests that incompatible input shapes are rejected."""
    with pytest.raises(ValueError):
        conversion(np.ones(3), np.ones(4))


def test_circularized_to_semi_major_overflow() -> None:
    """Tests that overflowing semi-major radii are rejected."""
    with pytest.raises(ValueError, match="floating-point range"):
        circularized_to_semi_major_hlr(np.finfo(float).max, 0.01)


@pytest.mark.parametrize(
    "conversion",
    [semi_major_to_circularized_hlr, circularized_to_semi_major_hlr],
)
def test_hlr_conversion_preserves_input_shape(
    conversion: Callable[[Arrayish, Arrayish], FloatArray],
) -> None:
    """Tests that HLR conversions preserve shapes for scalar axis ratios."""
    assert conversion(0.5, 0.8).shape == ()
    assert conversion(np.ones(5), 0.8).shape == (5,)
    assert conversion(np.ones((3, 4)), 0.8).shape == (3, 4)


@pytest.mark.parametrize(
    "conversion",
    [semi_major_to_circularized_hlr, circularized_to_semi_major_hlr],
)
def test_hlr_conversion_accepts_empty_arrays(
    conversion: Callable[[Arrayish, Arrayish], FloatArray],
) -> None:
    """Tests that HLR conversions support empty arrays."""
    assert conversion(np.array([]), 0.8).size == 0
    assert conversion(np.array([]), np.array([])).size == 0
