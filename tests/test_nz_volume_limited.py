"""Tests for volume-limited redshift distributions."""

import numpy as np
import pytest

from binny.nz import (
    nz_model,
    nz_upper_bound,
    volume_limited_distribution,
)


def test_volume_limited_shape():
    z = np.linspace(0.0, 2.0, 1001)

    result = volume_limited_distribution(z, 0.4, 1.0, volume_weight_fn=lambda z: z**2)

    expected = np.where((z >= 0.4) & (z <= 1.0), z**2, 0.0)

    np.testing.assert_allclose(result, expected)


def test_volume_limited_normalization():
    z = np.linspace(0.0, 2.0, 1001)

    result = volume_limited_distribution(
        z,
        0.4,
        1.0,
        volume_weight_fn=lambda z: z**2,
        normalize=True,
    )

    assert np.trapezoid(result, z) == pytest.approx(1.0)


def test_volume_limited_registry():
    z = np.linspace(0.0, 2.0, 1001)

    result = nz_model(
        "volume_limited",
        z,
        zmin=0.4,
        zmax=1.0,
        volume_weight_fn=lambda z: z**2,
    )

    expected = volume_limited_distribution(z, 0.4, 1.0, volume_weight_fn=lambda z: z**2)

    np.testing.assert_allclose(result, expected)


def test_volume_limited_extent():
    assert nz_upper_bound("volume_limited", zmin=0.4, zmax=1.0) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "zmin,zmax",
    [
        (-0.1, 1.0),
        (1.0, 0.4),
        (0.4, 0.4),
        (np.nan, 1.0),
        (0.4, np.inf),
    ],
)
def test_volume_limited_invalid_bounds(zmin, zmax):
    with pytest.raises(ValueError):
        volume_limited_distribution(
            np.linspace(0.0, 2.0, 101),
            zmin,
            zmax,
            volume_weight_fn=lambda z: z**2,
        )


def test_volume_limited_missing_backend():
    with pytest.raises(ValueError, match="Supply cosmo"):
        volume_limited_distribution(np.linspace(0.0, 2.0, 101), 0.4, 1.0)


@pytest.mark.parametrize("value", [-1.0, np.nan, np.inf])
def test_volume_limited_invalid_weights(value):
    with pytest.raises(ValueError, match="Volume weights"):
        volume_limited_distribution(
            np.linspace(0.0, 2.0, 101),
            0.4,
            1.0,
            volume_weight_fn=lambda z: np.full_like(z, value),
        )


def test_volume_limited_invalid_weight_shape():
    with pytest.raises(ValueError, match="Invalid volume-weight shape"):
        volume_limited_distribution(
            np.linspace(0.0, 2.0, 101),
            0.4,
            1.0,
            volume_weight_fn=lambda z: np.ones(1),
        )


def test_volume_limited_ccl():
    ccl = pytest.importorskip("pyccl")

    from binny.cosmology.ccl_wrappers import comoving_volume_weight

    cosmo = ccl.CosmologyVanillaLCDM()
    z = np.linspace(0.0, 2.0, 1001)

    result = volume_limited_distribution(z, 0.4, 1.0, cosmo=cosmo)

    mask = (z >= 0.4) & (z <= 1.0)
    expected = np.zeros_like(z)
    expected[mask] = comoving_volume_weight(cosmo, z[mask])

    np.testing.assert_allclose(result, expected)


def test_volume_limited_cosmology_mapping():
    ccl = pytest.importorskip("pyccl")

    params = {
        "Omega_c": 0.25,
        "Omega_b": 0.05,
        "h": 0.7,
        "sigma8": 0.8,
        "n_s": 0.96,
        "transfer_function": "eisenstein_hu",
    }

    z = np.linspace(0.0, 2.0, 1001)

    result = volume_limited_distribution(z, 0.4, 1.0, cosmology=params)

    expected = volume_limited_distribution(z, 0.4, 1.0, cosmo=ccl.Cosmology(**params))

    np.testing.assert_allclose(result, expected)


def test_volume_limited_invalid_extent():
    with pytest.raises(ValueError):
        nz_upper_bound("volume_limited", zmin=-0.1, zmax=1.0)
