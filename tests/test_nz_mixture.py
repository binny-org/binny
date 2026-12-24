"""Tests for population-weighted redshift distribution mixtures."""

import numpy as np
import pytest

from binny.nz import mixture_distribution, nz_model, nz_upper_bound
from binny.utils.normalization import normalize_1d


@pytest.fixture
def components():
    return [
        {
            "model": "smail",
            "params": {"z0": 0.3, "alpha": 2.0, "beta": 1.5},
            "weight": 2.0,
        },
        {
            "model": "gaussian",
            "params": {"mu": 0.8, "sigma": 0.1},
            "weight": 3.0,
        },
    ]


def test_mixture_population_weights(components):
    z = np.linspace(0.0, 3.0, 1501)

    first = normalize_1d(z, nz_model("smail", z, **components[0]["params"]))
    second = normalize_1d(z, nz_model("gaussian", z, **components[1]["params"]))

    result = mixture_distribution(z, components)

    np.testing.assert_allclose(result, 0.4 * first + 0.6 * second)
    assert np.trapezoid(result, z) == pytest.approx(1.0)


def test_mixture_registry(components):
    z = np.linspace(0.0, 3.0, 1501)

    np.testing.assert_allclose(
        nz_model("mixture", z, components=components),
        mixture_distribution(z, components),
    )


def test_mixture_weight_scale_invariance(components):
    z = np.linspace(0.0, 3.0, 1501)
    expected = mixture_distribution(z, components)

    for component in components:
        component["weight"] *= 1000.0

    np.testing.assert_allclose(mixture_distribution(z, components), expected)


def test_mixture_default_weights(components):
    z = np.linspace(0.0, 3.0, 1501)

    for component in components:
        component.pop("weight")

    expected = sum(
        normalize_1d(z, nz_model(c["model"], z, **c["params"])) for c in components
    ) / len(components)

    np.testing.assert_allclose(mixture_distribution(z, components), expected)


def test_mixture_zero_weight(components):
    z = np.linspace(0.0, 3.0, 1501)
    components[1]["weight"] = 0.0

    expected = normalize_1d(z, nz_model("smail", z, **components[0]["params"]))

    np.testing.assert_allclose(mixture_distribution(z, components), expected)


@pytest.mark.parametrize(
    "weights",
    [
        [-1.0, 1.0],
        [0.0, 0.0],
        [np.nan, 1.0],
        [np.inf, 1.0],
    ],
)
def test_mixture_invalid_weights(components, weights):
    z = np.linspace(0.0, 3.0, 1501)

    for component, weight in zip(components, weights, strict=True):
        component["weight"] = weight

    with pytest.raises(ValueError, match="Invalid mixture weights"):
        mixture_distribution(z, components)


def test_mixture_empty():
    z = np.linspace(0.0, 3.0, 1501)

    with pytest.raises(ValueError, match="Invalid mixture weights"):
        mixture_distribution(z, [])


def test_mixture_extent(components):
    expected = max(nz_upper_bound(c["model"], **c["params"]) for c in components)

    assert nz_upper_bound("mixture", components=components) == pytest.approx(expected)


def test_mixture_extent_zero_weight(components):
    components[0]["weight"] = 0.0

    assert nz_upper_bound("mixture", components=components) == pytest.approx(
        nz_upper_bound("gaussian", **components[1]["params"])
    )
