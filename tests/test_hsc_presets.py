"""Tests for released HSC survey presets."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from binny.surveys import build_survey_tomography

ROOT = Path(__file__).resolve().parents[1] / "src/binny/surveys"

SAMPLES = [
    ("y1", "source", 4),
    ("y3", "source", 4),
    ("y3", "lens", 3),
]


def _load_data(year, role):
    path = ROOT / "data/hsc" / year / f"nz_{role}.txt"
    return np.genfromtxt(path, names=True)


def _load_entry(year, role):
    config = yaml.safe_load((ROOT / "configs/hsc_survey_specs.yaml").read_text())

    return next(
        entry for entry in config["tomography"] if entry["year"] == year and entry["role"] == role
    )


@pytest.mark.parametrize("year,role,n_bins", SAMPLES)
def test_hsc_released_distributions(year, role, n_bins):
    """Tests the validity of the released redshift distributions."""
    data = _load_data(year, role)
    entry = _load_entry(year, role)

    z = data[entry["bins"]["source"]["z_col"]]

    assert np.all(np.isfinite(z))
    assert np.all(np.diff(z) > 0)

    if "z_low" in data.dtype.names:
        assert np.all(data["z_low"] < z)
        assert np.all(z < data["z_high"])

    for index in range(1, n_bins + 1):
        nz = data[f"bin{index}"]

        assert np.all(np.isfinite(nz))
        assert np.all(nz >= 0)
        assert np.trapezoid(nz, z) > 0


@pytest.mark.parametrize("year,role,n_bins", SAMPLES)
def test_hsc_preset_metadata(year, role, n_bins):
    """Tests the consistency of HSC preset metadata."""
    entry = _load_entry(year, role)
    properties = entry["sample_properties"]

    assert entry["bins"]["n_bins"] == n_bins
    assert len(properties["provenance"]["source_file_sha256"]) == 64

    selection = properties["selection"]

    if "edges" in selection:
        edges = np.asarray(selection["edges"])

        assert len(edges) == n_bins + 1
        assert np.all(np.diff(edges) > 0)

    if "intervals" in selection:
        intervals = np.asarray(selection["intervals"])

        assert intervals.shape == (n_bins, 2)
        assert np.all(intervals[:, 1] > intervals[:, 0])
        assert np.all(intervals[1:, 0] >= intervals[:-1, 1])


@pytest.mark.parametrize("year,role,n_bins", SAMPLES)
def test_hsc_tomography(year, role, n_bins):
    """Tests that tomography preserves the released bin shapes."""
    entry = _load_entry(year, role)
    data = _load_data(year, role)

    tomo = build_survey_tomography(
        "hsc",
        year=year,
        role=role,
        include_survey_metadata=True,
        include_tomo_metadata=True,
    )

    z = data[entry["bins"]["source"]["z_col"]]

    np.testing.assert_array_equal(tomo.z, z)
    assert len(tomo.bins) == n_bins

    for index in range(n_bins):
        raw = data[f"bin{index + 1}"]
        expected = raw / np.trapezoid(raw, z)

        np.testing.assert_allclose(tomo.bins[index], expected)
        np.testing.assert_allclose(
            np.trapezoid(tomo.bins[index], z),
            1.0,
        )


@pytest.mark.parametrize("year", ["y1", "y3"])
def test_hsc_source_parent(year):
    """Tests the unweighted reconstruction of the source parent."""
    data = _load_data(year, "source")
    entry = _load_entry(year, "source")

    tomo = build_survey_tomography(
        "hsc",
        year=year,
        role="source",
        include_tomo_metadata=True,
    )

    columns = entry["bins"]["source"]["bin_cols"].values()
    expected = np.sum([data[column] for column in columns], axis=0)

    np.testing.assert_allclose(tomo.nz, expected)

    assert tomo.metadata["inputs"]["parent_source"] == "sum_of_bins"
    assert not entry["sample_properties"]["parent_distribution"]["population_weights_available"]


def test_hsc_lens_parent():
    """Tests the galaxy-count-weighted lens parent reconstruction."""
    entry = _load_entry("y3", "lens")
    properties = entry["sample_properties"]

    data = _load_data("y3", "lens")
    counts = np.asarray(properties["galaxy_counts"]["per_bin"])

    tomo = build_survey_tomography(
        "hsc",
        year="y3",
        role="lens",
        include_tomo_metadata=True,
    )

    columns = entry["bins"]["source"]["bin_cols"].values()
    raw = np.stack([data[column] for column in columns])

    np.testing.assert_array_equal(raw.sum(axis=1), counts)

    expected = np.average(
        raw / np.trapezoid(raw, tomo.z, axis=1)[:, None],
        weights=counts,
        axis=0,
    )

    np.testing.assert_allclose(tomo.nz, expected)
    np.testing.assert_allclose(np.trapezoid(tomo.nz, tomo.z), 1.0)

    assert counts.sum() == properties["total_galaxy_count"]
    assert tomo.metadata["inputs"]["parent_source"] == "weighted_bins"
    assert properties["parent_distribution"]["population_weights_available"]


def test_hsc_config_reproducibility():
    """Tests reproducibility of the packaged survey configuration."""
    from binny.surveys.scripts.build_hsc_presets import build_hsc_presets

    expected = yaml.safe_load((ROOT / "configs/hsc_survey_specs.yaml").read_text())

    actual = build_hsc_presets(ROOT / "data/hsc")

    assert actual == expected


def test_hsc_cosmosis_provenance():
    """Tests attribution of the independent CosmoSIS validation product."""
    entry = _load_entry("y3", "source")
    provenance = entry["sample_properties"]["provenance"]
    validation = provenance["cross_validation"]

    assert validation["project"] == "CosmoSIS Standard Library"
    assert len(validation["repository_commit"]) == 40
    assert len(validation["source_file_sha256"]) == 64
    assert validation["comparison"] == ("identical_redshift_grids_and_distributions")


@pytest.mark.parametrize("scheme", ["equidistant", "equal_number"])
@pytest.mark.parametrize("n_bins", [4, 6])
def test_hsc_custom_lens_tomography(scheme, n_bins):
    """Tests custom binning of the count-weighted lens population."""
    result = build_survey_tomography(
        "hsc",
        year="y3",
        role="lens",
        overrides={
            "kind": "deterministic",
            "bins": {
                "scheme": scheme,
                "range": [0.11, 0.74],
                "n_bins": n_bins,
            },
            "normalize_bins": False,
        },
    )

    assert result.n_bins == n_bins
    assert np.all(np.isfinite(result.nz))
    assert np.all(result.nz >= 0)

    for curve in result.bins.values():
        assert curve.shape == result.z.shape
        assert np.all(np.isfinite(curve))
        assert np.all(curve >= 0)
        assert np.trapezoid(curve, result.z) > 0


@pytest.mark.parametrize("year", ["y1", "y3"])
@pytest.mark.parametrize("scheme", ["equidistant", "equal_number"])
def test_hsc_custom_source_tomography(year, scheme):
    """Tests custom source binning with explicit population weights."""
    entry = _load_entry(year, "source")
    n_original = entry["bins"]["n_bins"]

    weights = {index: 1.0 for index in range(n_original)}

    result = build_survey_tomography(
        "hsc",
        year=year,
        role="source",
        overrides={
            "kind": "deterministic",
            "parent_bin_weights": weights,
            "bins": {
                "scheme": scheme,
                "range": [0.025, 3.5],
                "n_bins": 6,
            },
            "normalize_bins": False,
        },
    )

    assert result.n_bins == 6
    assert np.all(np.isfinite(result.nz))
    assert np.all(result.nz >= 0)

    for curve in result.bins.values():
        assert curve.shape == result.z.shape
        assert np.all(np.isfinite(curve))
        assert np.all(curve >= 0)
        assert np.trapezoid(curve, result.z) > 0


@pytest.mark.parametrize("year", ["y1", "y3"])
def test_hsc_custom_source_requires_parent(year):
    """Tests that unknown source population weights are not assumed."""
    with pytest.raises(ValueError):
        build_survey_tomography(
            "hsc",
            year=year,
            role="source",
            overrides={
                "kind": "deterministic",
                "bins": {
                    "scheme": "equal_number",
                    "range": [0.025, 3.5],
                    "n_bins": 6,
                },
            },
        )


def test_hsc_analysis_metadata():
    """Tests preservation of published HSC analysis choices."""
    result = build_survey_tomography(
        "hsc",
        year="y3",
        role="source",
        include_survey_metadata=True,
    )

    analysis = result.survey_metadata["survey_meta"]["analysis"]

    assert analysis["y3_cosmic_shear_fourier"]["multipole_ranges"]["cosmic_shear"] == {
        "min": 300,
        "max": 1800,
    }

    joint = analysis["y3_3x2pt"]

    assert joint["bin_numbering"] == "one_based"

    assert joint["excluded_correlation_pairs"]["galaxy_galaxy_lensing"]["pairs"] == [[1, 1], [2, 1]]

    assert result.n_bins == 4
