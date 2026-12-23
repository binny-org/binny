"""Tests for released KiDS survey presets."""

from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1] / "src/binny/surveys"

RELEASES = [
    ("450", 4),
    ("kv450", 5),
    ("1000", 5),
    ("1000_vdb22", 5),
    ("legacy", 6),
]


@pytest.mark.parametrize("release,n_bins", RELEASES)
def test_kids_released_distributions(release, n_bins):
    """Tests that released KiDS distributions have valid redshift grids and bins."""
    path = ROOT / "data/kids" / release / "nz_source.txt"
    data = np.genfromtxt(path, names=True)

    assert np.all(np.isfinite(data["z_mid"]))
    assert np.all(np.diff(data["z_mid"]) > 0)
    assert np.all(data["z_low"] < data["z_mid"])
    assert np.all(data["z_mid"] < data["z_high"])

    for i in range(1, n_bins + 1):
        nz = data[f"bin{i}"]

        assert np.all(np.isfinite(nz))
        assert np.all(nz >= 0)
        assert np.sum(nz * (data["z_high"] - data["z_low"])) > 0


@pytest.mark.parametrize("release,n_bins", RELEASES)
def test_kids_preset_metadata(release, n_bins):
    """Tests that KiDS presets contain consistent selection and provenance metadata."""
    config = yaml.safe_load((ROOT / "configs/kids_survey_specs.yaml").read_text())

    entry = next(item for item in config["tomography"] if item["year"] == release)

    properties = entry["sample_properties"]
    edges = properties["selection"]["edges"]

    assert entry["role"] == "source"
    assert entry["bins"]["n_bins"] == n_bins
    assert len(edges) == n_bins + 1
    assert np.all(np.diff(edges) > 0)
    assert len(properties["provenance"]["source_archive_sha256"]) == 64

    for key in ("released_number_density", "released_ellipticity_dispersion"):
        if key in properties:
            values = np.asarray(properties[key]["per_bin"])

            assert len(values) == n_bins
            assert np.all(np.isfinite(values))
            assert np.all(values > 0)


@pytest.mark.parametrize("release", ["1000", "1000_vdb22", "legacy"])
def test_kids_fits_metadata_preserved(release):
    """Tests that KiDS presets preserve the extracted FITS header quantities."""
    metadata = yaml.safe_load((ROOT / "data/kids" / release / "nz_source.yaml").read_text())

    config = yaml.safe_load((ROOT / "configs/kids_survey_specs.yaml").read_text())

    entry = next(item for item in config["tomography"] if item["year"] == release)

    properties = entry["sample_properties"]

    assert properties["released_number_density"]["per_bin"] == metadata["NGAL"]
    assert properties["released_ellipticity_dispersion"]["per_bin"] == metadata["SIG_E"]


@pytest.mark.parametrize("release,n_bins", RELEASES)
def test_kids_shape_noise_available(release, n_bins):
    """Tests that every KiDS preset provides per-bin ellipticity dispersions."""
    config = yaml.safe_load((ROOT / "configs/kids_survey_specs.yaml").read_text())

    entry = next(item for item in config["tomography"] if item["year"] == release)

    properties = entry["sample_properties"]
    published = properties.get("published_shape_statistics", {})
    released = properties.get("released_ellipticity_dispersion", {})

    values = [
        published.get("ellipticity_dispersion", {}).get("per_bin"),
        released.get("per_bin"),
    ]

    assert any(value is not None for value in values)

    for value in values:
        if value is not None:
            assert len(value) == n_bins
            assert np.all(np.isfinite(value))
            assert np.all(np.asarray(value) > 0)
