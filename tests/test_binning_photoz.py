"""Tests for photometric-redshift densities and assignment probabilities."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.special import erf

from binny.binning import (
    photoz_assignment,
    photoz_assignment_probability,
    photoz_probability_density,
)


def test_zero_scatter_is_deterministic():
    """Tests that zero scatter produces deterministic bin assignment."""
    z = np.array([0.0, 0.5, 1.0, 1.5, 2.0])

    actual = photoz_assignment_probability(
        z,
        bin_min=0.5,
        bin_max=1.5,
        scatter_scale=0.0,
        mean_offset=0.0,
    )

    assert_array_equal(actual, [0.0, 1.0, 1.0, 0.0, 0.0])


def test_gaussian_probability_matches_analytic_cdf():
    """Tests that Gaussian assignment matches the analytic CDF."""
    z = np.linspace(0.0, 2.0, 101)
    scatter = 0.05
    offset = 0.02
    scale = 1.03
    lower, upper = 0.5, 1.0

    actual = photoz_assignment_probability(
        z,
        lower,
        upper,
        scatter,
        offset,
        mean_scale=scale,
    )

    mu = scale * z - offset
    sigma = scatter * (1.0 + z)
    expected = 0.5 * (
        erf((upper - mu) / (np.sqrt(2.0) * sigma)) - erf((lower - mu) / (np.sqrt(2.0) * sigma))
    )

    assert_allclose(actual, expected, rtol=1e-13, atol=1e-13)


def test_outlier_mixture_matches_weighted_components():
    """Tests that the outlier mixture equals the weighted Gaussian components."""
    z = np.linspace(0.0, 2.0, 101)
    fraction = 0.3

    core = photoz_assignment_probability(z, 0.5, 1.0, 0.03, 0.0)
    outlier = photoz_assignment_probability(z, 0.5, 1.0, 0.2, 0.15)

    actual = photoz_assignment_probability(
        z,
        0.5,
        1.0,
        0.03,
        0.0,
        outlier_frac=fraction,
        outlier_scatter_scale=0.2,
        outlier_mean_offset=0.15,
    )

    assert_allclose(
        actual,
        (1.0 - fraction) * core + fraction * outlier,
        rtol=1e-13,
        atol=1e-13,
    )


def test_outlier_fraction_one_matches_outlier_component():
    """Tests that a unit outlier fraction selects only the outlier component."""
    z = np.linspace(0.0, 2.0, 101)

    actual = photoz_assignment_probability(
        z,
        0.5,
        1.0,
        0.03,
        0.0,
        outlier_frac=1.0,
        outlier_scatter_scale=0.2,
        outlier_mean_offset=0.15,
    )

    expected = photoz_assignment_probability(z, 0.5, 1.0, 0.2, 0.15)

    assert_allclose(actual, expected)


def test_zero_outlier_fraction_does_not_require_outlier_scatter():
    """Tests that disabled outliers do not require an outlier scatter scale."""
    z = np.linspace(0.0, 2.0, 101)

    actual = photoz_assignment_probability(z, 0.5, 1.0, 0.05, 0.0, outlier_frac=0.0)
    expected = photoz_assignment_probability(z, 0.5, 1.0, 0.05, 0.0)

    assert_array_equal(actual, expected)


def test_per_bin_parameters_match_individual_probabilities():
    """Tests that per-bin parameters reproduce individual bin probabilities."""
    z = np.linspace(0.0, 2.0, 101)
    edges = np.array([0.0, 0.5, 1.0, 2.0])

    scatter = [0.02, 0.04, 0.06]
    offset = [0.0, 0.01, -0.02]
    fractions = [0.0, 0.1, 0.2]

    actual = photoz_assignment(
        z,
        edges,
        scatter_scale=scatter,
        mean_offset=offset,
        outlier_frac=fractions,
        outlier_scatter_scale=0.2,
    )

    expected = np.stack(
        [
            photoz_assignment_probability(
                z,
                edges[i],
                edges[i + 1],
                scatter[i],
                offset[i],
                outlier_frac=fractions[i],
                outlier_scatter_scale=0.2,
            )
            for i in range(3)
        ]
    )

    assert actual.shape == (3, z.size)
    assert_allclose(actual, expected)


def test_scalar_parameters_broadcast_to_all_bins():
    """Tests that scalar photo-z parameters broadcast across all bins."""
    z = np.linspace(0.0, 2.0, 101)
    edges = np.array([0.0, 0.5, 1.0, 2.0])

    actual = photoz_assignment(
        z,
        edges,
        scatter_scale=0.05,
        mean_offset=0.01,
    )

    assert actual.shape == (3, z.size)

    for i in range(3):
        expected = photoz_assignment_probability(z, edges[i], edges[i + 1], 0.05, 0.01)
        assert_allclose(actual[i], expected)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"outlier_frac": -0.1}, "outlier_frac"),
        ({"outlier_frac": 1.1}, "outlier_frac"),
        ({"outlier_frac": 0.2}, "outlier_scatter_scale"),
        ({"scatter_scale": -0.1}, "scatter_scale"),
        ({"mean_scale": 0.0}, "mean_scale"),
        (
            {
                "outlier_frac": 0.2,
                "outlier_scatter_scale": -0.1,
            },
            "outlier_scatter_scale",
        ),
        (
            {
                "outlier_frac": 0.2,
                "outlier_scatter_scale": 0.1,
                "outlier_mean_scale": 0.0,
            },
            "outlier_mean_scale",
        ),
    ],
)
def test_invalid_parameters_raise(kwargs, message):
    """Tests that invalid photo-z parameters raise informative errors."""
    params = {
        "scatter_scale": 0.05,
        "mean_offset": 0.0,
        **kwargs,
    }

    with pytest.raises(ValueError, match=message):
        photoz_assignment_probability(
            np.linspace(0.0, 2.0, 101),
            0.5,
            1.0,
            **params,
        )


def test_invalid_per_bin_parameter_length_raises():
    """Tests that incorrect per-bin parameter lengths are rejected."""
    with pytest.raises(ValueError):
        photoz_assignment(
            np.linspace(0.0, 2.0, 101),
            np.array([0.0, 0.5, 1.0, 2.0]),
            scatter_scale=[0.02, 0.04],
        )


def test_photoz_density_matches_gaussian():
    """Tests that the density matches the analytic Gaussian."""
    z = np.linspace(0.0, 2.0, 101)
    z_ph = np.linspace(0.1, 2.1, 101)

    scatter = 0.05
    offset = 0.02
    scale = 1.03

    mu = scale * z - offset
    sigma = scatter * (1.0 + z)

    expected = np.exp(-0.5 * ((z_ph - mu) / sigma) ** 2) / (np.sqrt(2.0 * np.pi) * sigma)

    actual = photoz_probability_density(
        z,
        z_ph,
        scatter,
        offset,
        mean_scale=scale,
    )

    assert_allclose(actual, expected, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("fraction", [0.0, 0.3, 1.0])
def test_photoz_density_normalization(fraction):
    """Tests that the conditional density integrates to unity."""
    z = np.linspace(0.0, 2.0, 21)
    z_ph = np.linspace(-8.0, 10.0, 10001)

    density = photoz_probability_density(
        z[:, None],
        z_ph[None, :],
        scatter_scale=0.05,
        mean_offset=0.02,
        outlier_frac=fraction,
        outlier_scatter_scale=0.2,
        outlier_mean_offset=0.15,
        outlier_mean_scale=1.1,
    )

    actual = np.trapezoid(density, z_ph, axis=-1)

    assert_allclose(actual, 1.0, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("fraction", [0.0, 0.3, 1.0])
def test_photoz_density_mixture(fraction):
    """Tests that the density equals the weighted Gaussian components."""
    z = np.linspace(0.0, 2.0, 101)
    z_ph = np.linspace(0.1, 2.1, 101)

    core = photoz_probability_density(z, z_ph, 0.03, 0.0)

    outlier = photoz_probability_density(
        z,
        z_ph,
        0.2,
        0.15,
        mean_scale=1.1,
    )

    actual = photoz_probability_density(
        z,
        z_ph,
        0.03,
        0.0,
        outlier_frac=fraction,
        outlier_scatter_scale=0.2,
        outlier_mean_offset=0.15,
        outlier_mean_scale=1.1,
    )

    expected = (1.0 - fraction) * core + fraction * outlier

    assert_allclose(actual, expected, rtol=1e-13, atol=1e-13)


def test_photoz_density_broadcasting():
    """Tests that true and photometric redshift arrays broadcast correctly."""
    z = np.linspace(0.0, 2.0, 21)
    z_ph = np.linspace(0.0, 3.0, 51)

    actual = photoz_probability_density(
        z[:, None],
        z_ph[None, :],
        0.05,
        0.0,
    )

    expected = np.stack([photoz_probability_density(value, z_ph, 0.05, 0.0) for value in z])

    assert actual.shape == (z.size, z_ph.size)
    assert_allclose(actual, expected)


def test_photoz_density_accepts_lists():
    """Tests that the density accepts list inputs."""
    z = [0.5, 1.0]
    z_ph = [0.6, 1.1]

    actual = photoz_probability_density(z, z_ph, 0.05, 0.0)

    expected = photoz_probability_density(
        np.asarray(z),
        np.asarray(z_ph),
        0.05,
        0.0,
    )

    assert_array_equal(actual, expected)


@pytest.mark.parametrize("fraction", [0.0, 0.3, 1.0])
def test_photoz_density_matches_assignment_probability(fraction):
    """Tests that integrating the density recovers bin assignment probabilities."""
    z = np.linspace(0.0, 2.0, 101)
    lower, upper = 0.5, 1.0
    z_ph = np.linspace(lower, upper, 10001)

    params = {
        "scatter_scale": 0.05,
        "mean_offset": 0.02,
        "mean_scale": 1.03,
        "outlier_frac": fraction,
        "outlier_scatter_scale": 0.2,
        "outlier_mean_offset": 0.15,
        "outlier_mean_scale": 1.1,
    }

    density = photoz_probability_density(
        z[:, None],
        z_ph[None, :],
        **params,
    )

    actual = np.trapezoid(density, z_ph, axis=-1)

    expected = photoz_assignment_probability(
        z,
        lower,
        upper,
        **params,
    )

    assert_allclose(actual, expected, rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"outlier_frac": -0.1}, "outlier_frac"),
        ({"outlier_frac": 1.1}, "outlier_frac"),
        ({"scatter_scale": -0.1}, "scatter_scale"),
        ({"mean_scale": 0.0}, "mean_scale"),
        ({"outlier_frac": 0.2}, "outlier_scatter_scale"),
        (
            {
                "outlier_frac": 0.2,
                "outlier_scatter_scale": -0.1,
            },
            "outlier_scatter_scale",
        ),
        (
            {
                "outlier_frac": 0.2,
                "outlier_scatter_scale": 0.1,
                "outlier_mean_scale": 0.0,
            },
            "outlier_mean_scale",
        ),
    ],
)
def test_photoz_density_invalid_parameters(kwargs, message):
    """Tests that invalid density parameters raise informative errors."""
    params = {
        "scatter_scale": 0.05,
        "mean_offset": 0.0,
        **kwargs,
    }

    with pytest.raises(ValueError, match=message):
        photoz_probability_density(0.5, 0.5, **params)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"scatter_scale": 0.0},
        {"scatter_scale": 0.0, "outlier_frac": 0.3, "outlier_scatter_scale": 0.2},
        {"outlier_frac": 0.3, "outlier_scatter_scale": 0.0},
        {"outlier_frac": 1.0, "outlier_scatter_scale": 0.0},
    ],
)
def test_photoz_density_rejects_active_zero_scatter(kwargs):
    """Tests that active deterministic components raise a Dirac delta error."""
    params = {
        "scatter_scale": 0.05,
        "mean_offset": 0.0,
        **kwargs,
    }

    with pytest.raises(ValueError, match="Dirac delta"):
        photoz_probability_density(0.5, 0.5, **params)


def test_photoz_density_ignores_inactive_zero_scatter():
    """Tests that inactive zero-scatter components do not affect the density."""
    z = np.linspace(0.0, 2.0, 101)

    core = photoz_probability_density(z, z, 0.05, 0.0)

    actual_core = photoz_probability_density(
        z,
        z,
        0.05,
        0.0,
        outlier_frac=0.0,
        outlier_scatter_scale=0.0,
    )

    outlier = photoz_probability_density(z, z, 0.2, 0.15)

    actual_outlier = photoz_probability_density(
        z,
        z,
        0.0,
        0.0,
        outlier_frac=1.0,
        outlier_scatter_scale=0.2,
        outlier_mean_offset=0.15,
    )

    assert_array_equal(actual_core, core)
    assert_array_equal(actual_outlier, outlier)
