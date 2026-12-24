"""Regression tests for Euclid simulation benchmark presets."""

from importlib import resources

import numpy as np
import pytest
import yaml

from binny.surveys import build_survey_tomography

_DATA = resources.files("binny.surveys") / "data" / "euclid"


def _load_reference(release):
    directory = _DATA / release

    with (directory / "nz_source.txt").open("r") as stream:
        data = np.loadtxt(stream, skiprows=1)

    metadata = yaml.safe_load((directory / "nz_source.yaml").read_text())

    columns = metadata["columns"]
    z = data[:, columns.index("z_mid")]
    curves = data[:, -metadata["n_bins"] :].T

    return z, curves, metadata


@pytest.mark.parametrize(
    ("year", "role", "n_bins"),
    [
        ("nominal", "source", 10),
        ("nominal", "lens", 4),
        ("dr1_like", "source", 6),
        ("dr3_like", "source", 13),
        ("dr3_like", "lens", 13),
    ],
)
def test_euclid_presets(year, role, n_bins):
    result = build_survey_tomography(
        "euclid",
        year=year,
        role=role,
    )

    assert result.n_bins == n_bins
    assert np.all(np.diff(result.z) > 0)
    assert np.isfinite(result.nz).all()
    assert np.all(result.nz >= 0)

    for curve in result.bins.values():
        assert np.isfinite(curve).all()
        assert np.all(curve >= 0)

        np.testing.assert_allclose(
            np.trapezoid(curve, result.z),
            1.0,
        )


@pytest.mark.parametrize(
    ("release", "role"),
    [
        ("dr1_like", "source"),
        ("dr3_like", "source"),
        ("dr3_like", "lens"),
    ],
)
def test_euclid_released_distributions(release, role):
    z, curves, metadata = _load_reference(release)

    result = build_survey_tomography(
        "euclid",
        year=release,
        role=role,
    )

    np.testing.assert_array_equal(result.z, z)

    norms = np.trapezoid(curves, z, axis=1)
    expected = curves / norms[:, None]

    np.testing.assert_allclose(
        np.stack(list(result.bins.values())),
        expected,
        rtol=1e-12,
        atol=1e-14,
    )

    assert result.n_bins == metadata["n_bins"]


@pytest.mark.parametrize(
    ("release", "n_samples"),
    [
        ("dr1_like", 3000),
        ("dr3_like", 1000),
    ],
)
def test_euclid_native_redshift_grid(release, n_samples):
    z, _, metadata = _load_reference(release)

    assert len(z) == n_samples
    assert len(z) == metadata["n_redshift_samples"]


def test_euclid_dr1_like_histogram_grid():
    z, curves, metadata = _load_reference("dr1_like")

    dz = metadata["redshift_step"]

    np.testing.assert_allclose(
        z,
        (np.arange(len(z)) + 0.5) * dz,
    )

    means = curves @ z / curves.sum(axis=1)

    np.testing.assert_allclose(
        means,
        metadata["released_mean_redshifts"],
        rtol=0,
        atol=2e-5,
    )


def test_euclid_dr1_like_parent():
    z, curves, _ = _load_reference("dr1_like")

    result = build_survey_tomography(
        "euclid",
        year="dr1_like",
        role="source",
    )

    np.testing.assert_allclose(
        result.nz,
        curves.sum(axis=0),
    )

    assert (
        result.spec["sample_properties"]["parent_distribution"]["population_weights_available"]
        is False
    )


@pytest.mark.parametrize("role", ["source", "lens"])
def test_euclid_dr3_like_population_weighting(role):
    z, curves, metadata = _load_reference("dr3_like")

    densities = np.asarray(metadata["number_density_arcmin2"])

    normalized = curves / np.trapezoid(curves, z, axis=1)[:, None]

    expected = np.average(
        normalized,
        axis=0,
        weights=densities,
    )

    result = build_survey_tomography(
        "euclid",
        year="dr3_like",
        role=role,
    )

    np.testing.assert_allclose(result.nz, expected)
    np.testing.assert_allclose(
        np.trapezoid(result.nz, z),
        1.0,
    )


def test_euclid_dr3_like_number_density():
    _, _, metadata = _load_reference("dr3_like")

    np.testing.assert_allclose(
        sum(metadata["number_density_arcmin2"]),
        24.27646,
        rtol=0,
        atol=1e-8,
    )


def test_euclid_dr3_like_shared_photometric_sample():
    source = build_survey_tomography(
        "euclid",
        year="dr3_like",
        role="source",
    )

    lens = build_survey_tomography(
        "euclid",
        year="dr3_like",
        role="lens",
    )

    np.testing.assert_array_equal(source.z, lens.z)
    np.testing.assert_array_equal(source.nz, lens.nz)

    for i in source.bins:
        np.testing.assert_array_equal(
            source.bins[i],
            lens.bins[i],
        )


@pytest.mark.parametrize("release", ["dr1_like", "dr3_like"])
def test_euclid_data_provenance(release):
    _, _, metadata = _load_reference(release)

    assert metadata["license"] == "CC-BY-4.0"
    assert metadata["doi"].startswith("10.5281/zenodo.")
    assert len(metadata["source_file_sha256"]) == 64
    assert metadata["data_kind"] == "simulation_benchmark"
    assert metadata["normalization"] == "original_released_values"
