"""Regression tests for the released DES survey presets."""

from importlib.resources import files
from pathlib import Path

import numpy as np
import pytest
import yaml

from binny.surveys import (
    build_survey_tomography,
    list_survey_presets,
    load_survey_config,
)
from binny.surveys.scripts.build_des_presets import build_des_presets
from binny.utils.normalization import integrate_1d

DATA = Path(str(files("binny.surveys.data"))) / "des"

SAMPLES = [
    ("y1", "lens", 5, 400),
    ("y1", "source", 4, 400),
    ("y3", "lens", 6, 159),
    ("y3", "source", 4, 300),
    ("y6", "lens", 6, 300),
    ("y6", "source", 4, 300),
]


def load_sample(year, role):
    """Load a DES preset with its metadata."""
    return build_survey_tomography(
        "des",
        year=year,
        role=role,
        include_survey_metadata=True,
        include_tomo_metadata=True,
    )


def test_des_preset_inventory():
    """Tests that all six DES presets are discoverable."""
    entries = list_survey_presets("des")

    expected = {(year, role) for year, role, _, _ in SAMPLES}
    actual = {(entry["year"], entry["role"]) for entry in entries}

    assert actual == expected
    assert len(entries) == len(expected)
    assert all(entry["kind"] == "predefined" for entry in entries)


@pytest.mark.parametrize("year,role,n_bins,n_z", SAMPLES)
def test_des_preset_dimensions(year, role, n_bins, n_z):
    """Tests that DES presets retain their released dimensions."""
    result = load_sample(year, role)

    assert result.n_bins == n_bins
    assert result.z.shape == (n_z,)
    assert set(result.bins) == set(range(n_bins))
    assert np.all(np.diff(result.z) > 0)


@pytest.mark.parametrize("year,role,n_bins,n_z", SAMPLES)
def test_des_preset_normalization(year, role, n_bins, n_z):
    """Tests that every released DES bin has unit integral."""
    result = load_sample(year, role)

    for curve in result.bins.values():
        assert np.all(np.isfinite(curve))
        assert integrate_1d(result.z, curve) == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("year,role,n_bins,n_z", SAMPLES)
def test_des_preset_original_values(year, role, n_bins, n_z):
    """Tests that DES presets preserve native grids and curve shapes."""
    result = load_sample(year, role)

    path = next((DATA / year).glob(f"*_nz_{role}.txt"))
    table = np.genfromtxt(path, names=True)

    np.testing.assert_array_equal(result.z, table["z_mid"])

    for index, curve in result.bins.items():
        raw = table[f"bin{index + 1}"]
        expected = raw / integrate_1d(result.z, raw)

        np.testing.assert_allclose(
            curve,
            expected,
            rtol=1e-13,
            atol=0.0,
        )


@pytest.mark.parametrize("year", ["y1", "y3"])
@pytest.mark.parametrize("role", ["lens", "source"])
def test_des_weighted_parent(year, role):
    """Tests that released NGAL values determine the weighted parent."""
    result = load_sample(year, role)

    path = next((DATA / year).glob(f"*_nz_{role}.yaml"))
    metadata = yaml.safe_load(path.read_text())

    weights = np.asarray(metadata["number_density_per_bin"])
    weights /= weights.sum()

    expected = np.sum(
        np.stack([weight * result.bins[index] for index, weight in enumerate(weights)]),
        axis=0,
    )

    np.testing.assert_allclose(result.nz, expected)
    assert integrate_1d(result.z, result.nz) == pytest.approx(1.0)


@pytest.mark.parametrize("role", ["source"])
def test_des_y6_parent_without_population_weights(role):
    """Tests that missing Y6 population weights are not fabricated."""
    result = load_sample("y6", role)

    path = next((DATA / "y6").glob(f"*_nz_{role}.txt"))
    table = np.genfromtxt(path, names=True)

    expected = np.sum(
        np.stack([table[f"bin{index + 1}"] for index in result.bins]),
        axis=0,
    )

    np.testing.assert_allclose(result.nz, expected)

    properties = result.spec["sample_properties"]
    parent = properties["parent_distribution"]

    assert parent["population_weights_available"] is False
    assert parent["definition"] == "sum_of_released_bins"


def test_des_y3_signed_samples():
    """Tests that released signed Y3 source samples are preserved."""
    result = load_sample("y3", "source")

    assert np.count_nonzero(result.bins[0] < 0) == 12


def test_des_y6_lens_analysis_exclusion():
    """Tests that the Y6 analysis exclusion does not remove a released bin."""
    result = load_sample("y6", "lens")

    assert result.n_bins == 6

    analysis = result.spec["sample_properties"]["fiducial_analysis"]

    assert analysis["excluded_bins"] == [2]
    assert analysis["bin_numbering"] == "DES one-based"


@pytest.mark.parametrize("year,role,n_bins,n_z", SAMPLES)
def test_des_preset_provenance(year, role, n_bins, n_z):
    """Tests that preset provenance matches the extracted metadata."""
    result = load_sample(year, role)

    path = next((DATA / year).glob(f"*_nz_{role}.yaml"))
    metadata = yaml.safe_load(path.read_text())

    provenance = result.spec["sample_properties"]["provenance"]

    for key in ("source_file", "source_sha256", "extension"):
        assert provenance[key] == metadata[key]

    assert provenance["collaboration"] == "DES Collaboration"
    assert provenance["release_url"].startswith("https://")


def test_des_generated_config():
    """Tests that the packaged DES configuration is reproducible."""
    assert build_des_presets(DATA) == load_survey_config("des")


def test_des_packaged_data_inventory():
    """Tests that only extracted DES data and attribution files are packaged."""
    paths = {path for path in DATA.rglob("*") if path.is_file()}

    attribution = {
        DATA / "ACKNOWLEDGMENTS.md",
        DATA / "LICENSING.md",
        DATA / "README.md",
    }

    assert attribution <= paths

    tables = paths - attribution

    assert len(tables) == 2 * len(SAMPLES)
    assert sum(path.suffix == ".txt" for path in tables) == len(SAMPLES)
    assert sum(path.suffix == ".yaml" for path in tables) == len(SAMPLES)
    assert all(path.with_suffix(".yaml") in tables for path in tables if path.suffix == ".txt")


@pytest.mark.parametrize("year", ["y1", "y3"])
@pytest.mark.parametrize("role", ["lens", "source"])
@pytest.mark.parametrize("scheme", ["equidistant", "equal_number"])
def test_des_custom_binning(year, role, scheme):
    """Tests that reconstructed DES parents support custom binning."""
    original = load_sample(year, role)

    result = build_survey_tomography(
        "des",
        year=year,
        role=role,
        overrides={
            "kind": "deterministic",
            "bins": {"scheme": scheme, "n_bins": 5},
        },
        include_tomo_metadata=True,
    )

    assert result.n_bins == 5
    np.testing.assert_array_equal(result.z, original.z)
    np.testing.assert_allclose(result.nz, original.nz)

    assert integrate_1d(result.z, result.nz) == pytest.approx(1.0)

    for curve in result.bins.values():
        if np.any(curve):
            assert integrate_1d(result.z, curve) == pytest.approx(1.0)
        else:
            np.testing.assert_array_equal(curve, np.zeros_like(curve))

    if scheme == "equal_number":
        assert all(np.any(curve) for curve in result.bins.values())


@pytest.mark.parametrize("year", ["y1", "y3"])
@pytest.mark.parametrize("role", ["lens", "source"])
def test_des_custom_edges(year, role):
    """Tests that DES parents support explicitly supplied bin edges."""
    original = load_sample(year, role)
    edges = np.linspace(original.z[0], original.z[-1], 4)

    result = build_survey_tomography(
        "des",
        year=year,
        role=role,
        overrides={
            "kind": "deterministic",
            "bins": {"edges": edges.tolist()},
        },
        include_tomo_metadata=True,
    )

    assert result.n_bins == 3
    np.testing.assert_allclose(result.nz, original.nz)
    np.testing.assert_allclose(result.metadata["bins"]["bin_edges"], edges)


@pytest.mark.parametrize("role", ["source"])
def test_des_y6_custom_binning_requires_parent_weights(role):
    """Tests that custom binning does not silently assume Y6 weights."""
    with pytest.raises(ValueError, match="population weights"):
        build_survey_tomography(
            "des",
            year="y6",
            role=role,
            overrides={
                "kind": "deterministic",
                "bins": {"scheme": "equal_number", "n_bins": 5},
            },
        )


@pytest.mark.parametrize("year", ["y1", "y3"])
@pytest.mark.parametrize("role", ["lens", "source"])
@pytest.mark.parametrize("scheme", ["equidistant", "equal_number"])
@pytest.mark.parametrize("kind", ["deterministic", "specz"])
def test_des_custom_population_conservation(year, role, scheme, kind):
    """Tests that full-range custom binning conserves the parent population."""
    result = build_survey_tomography(
        "des",
        year=year,
        role=role,
        overrides={
            "kind": kind,
            "normalize_bins": False,
            "bins": {"scheme": scheme, "n_bins": 5},
        },
    )

    recovered = np.sum(list(result.bins.values()), axis=0)

    np.testing.assert_allclose(recovered, result.nz, rtol=1e-12, atol=1e-14)

    assert integrate_1d(result.z, recovered) == pytest.approx(1.0)


@pytest.mark.parametrize("role,n_bins", [("lens", 6), ("source", 4)])
def test_des_y6_custom_parent_weights(role, n_bins):
    """Tests that supplied population weights reconstruct the parent distribution."""
    original = build_survey_tomography("des", year="y6", role=role)

    weights = {i: float(i + 1) for i in range(n_bins)}
    fractions = np.array(list(weights.values()))
    fractions /= fractions.sum()

    expected = sum(
        fractions[i] * original[i] / integrate_1d(original.z, original[i]) for i in range(n_bins)
    )

    result = build_survey_tomography(
        "des",
        year="y6",
        role=role,
        overrides={
            "kind": "deterministic",
            "parent_bin_weights": weights,
            "bins": {
                "scheme": "equal_number",
                "n_bins": 5,
            },
            "normalize_bins": False,
        },
    )

    assert result.n_bins == 5
    np.testing.assert_array_equal(result.z, original.z)
    np.testing.assert_allclose(result.nz, expected, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(
        sum(result[i] for i in result.bin_indices),
        expected,
        rtol=1e-12,
        atol=1e-14,
    )


@pytest.mark.parametrize("role", ["lens", "source"])
def test_des_y6_invalid_parent_weights(role):
    """Tests that incomplete population weights are rejected."""
    with pytest.raises(ValueError):
        build_survey_tomography(
            "des",
            year="y6",
            role=role,
            overrides={
                "kind": "deterministic",
                "parent_bin_weights": {0: 1.0},
                "bins": {
                    "scheme": "equal_number",
                    "n_bins": 5,
                },
            },
        )


def test_des_parent_weights_without_custom_binning():
    """Tests that custom parent weights require custom binning."""
    with pytest.raises(ValueError, match="requires custom binning"):
        build_survey_tomography(
            "des",
            year="y6",
            role="source",
            overrides={"parent_bin_weights": {0: 1.0}},
        )


def test_des_predefined_rejects_parent_override():
    """Tests that predefined tomography rejects an incompatible parent override."""
    with pytest.raises(ValueError, match="explicit parent nz override"):
        build_survey_tomography(
            "des",
            year="y6",
            role="source",
            overrides={
                "nz": {
                    "model": "gaussian",
                    "params": {"mu": 0.8, "sigma": 0.2},
                },
            },
        )


def test_des_conflicting_parent_overrides():
    """Tests that explicit parent models and population weights cannot coexist."""
    with pytest.raises(ValueError, match="not both"):
        build_survey_tomography(
            "des",
            year="y6",
            role="source",
            overrides={
                "kind": "deterministic",
                "parent_bin_weights": {i: 1.0 for i in range(4)},
                "nz": {
                    "model": "gaussian",
                    "params": {"mu": 0.8, "sigma": 0.2},
                },
                "bins": {
                    "scheme": "equal_number",
                    "n_bins": 5,
                },
            },
        )


@pytest.mark.parametrize(
    "year,role,n_bins",
    [
        ("y1", "lens", 5),
        ("y1", "source", 4),
        ("y3", "lens", 6),
        ("y3", "source", 4),
        ("y6", "lens", 6),
        ("y6", "source", 4),
    ],
)
def test_des_custom_photoz_binning(year, role, n_bins):
    """Tests that released distributions support custom photometric selections."""
    weights = {i: float(i + 1) for i in range(n_bins)}

    overrides = {
        "parent_bin_weights": weights,
        "bins": {
            "scheme": "equidistant",
            "n_bins": 5,
        },
        "normalize_bins": False,
    }

    deterministic = build_survey_tomography(
        "des",
        year=year,
        role=role,
        overrides={**overrides, "kind": "deterministic"},
    )

    photometric = build_survey_tomography(
        "des",
        year=year,
        role=role,
        overrides={
            **overrides,
            "kind": "photoz",
            "uncertainties": {
                "scatter_scale": 0.05,
                "mean_offset": 0.0,
            },
        },
    )

    assert photometric.n_bins == 5

    np.testing.assert_array_equal(photometric.z, deterministic.z)
    np.testing.assert_allclose(photometric.nz, deterministic.nz)

    selected = np.stack([photometric[i] for i in photometric.bin_indices])

    assert np.all(np.isfinite(selected))
    assert np.all(selected >= 0.0)
    assert np.all(selected.sum(axis=0) <= photometric.nz + 1e-12)

    assert not np.allclose(
        selected,
        np.stack([deterministic[i] for i in deterministic.bin_indices]),
    )

    provenance = photometric.spec["sample_properties"]["parent_distribution"]

    assert provenance["definition"] == "weighted_released_bins"
    assert provenance["weight_source"] == "user_supplied"
    assert provenance["bin_weights"] == weights


@pytest.mark.parametrize("role", ["lens", "source"])
def test_des_y6_public_provenance(role):
    """Tests that Y6 provenance identifies the public distribution source."""
    cfg = build_des_presets(DATA)
    entry = next(
        entry for entry in cfg["tomography"] if entry["year"] == "y6" and entry["role"] == role
    )
    provenance = entry["sample_properties"]["provenance"]

    assert provenance["distribution_source"] == "CosmoSIS standard library"
    assert provenance["distribution_release"] == (
        "https://github.com/cosmosis-developers/cosmosis-standard-library/pull/248"
    )
    assert provenance["redistribution_status"] == "unverified"
    assert "original_file_location" not in provenance


@pytest.mark.parametrize("release", ["y3", "y6"])
def test_des_source_bin_conditionalization(release):
    """Tests that source calibration records bin conditionalization."""
    cfg = build_des_presets(DATA)
    entry = next(
        entry
        for entry in cfg["tomography"]
        if entry["year"] == release and entry["role"] == "source"
    )
    parent = entry["sample_properties"]["parent_distribution"]

    assert parent["bin_conditionalization"] is True


def test_des_y6_source_population_weight_definition():
    """Tests that Y6 source population weights are defined but not fabricated."""
    cfg = build_des_presets(DATA)
    entry = next(
        entry for entry in cfg["tomography"] if entry["year"] == "y6" and entry["role"] == "source"
    )
    parent = entry["sample_properties"]["parent_distribution"]

    assert parent["population_weight_definition"] == (
        "sum_of_statistical_shear_weight_times_response"
    )
    assert parent["population_weights_available"] is False
    assert parent["directly_calibrated_parent_available"] is False
    assert parent["calibration_reference"]["arxiv"] == "2510.23566"
    assert "bin_weights" not in entry["bins"]


def test_des_y6_lens_population_weight_definition():
    """Tests that source-specific calibration is not assigned to Y6 lenses."""
    cfg = build_des_presets(DATA)
    entry = next(
        entry for entry in cfg["tomography"] if entry["year"] == "y6" and entry["role"] == "lens"
    )
    parent = entry["sample_properties"]["parent_distribution"]

    assert parent["population_weights_available"] is True
    assert parent["population_weight_definition"] == "raw_galaxy_count"
    assert "bin_conditionalization" not in parent
    assert parent["systematic_weight_sums_available"] is False
    assert list(entry["bins"]["bin_weights"].values()) == [
        1852538,
        1335294,
        1413738,
        1783834,
        1391521,
        1409280,
    ]


def test_des_y6_lens_weighted_parent():
    """Tests that published Y6 lens counts determine the reconstructed parent."""
    result = load_sample("y6", "lens")

    weights = np.asarray(
        [1852538, 1335294, 1413738, 1783834, 1391521, 1409280],
        dtype=float,
    )
    weights /= weights.sum()

    expected = sum(weights[i] * result.bins[i] for i in range(result.n_bins))

    np.testing.assert_allclose(result.nz, expected)
    assert integrate_1d(result.z, result.nz) == pytest.approx(1.0)


def test_des_y6_lens_custom_binning():
    """Tests that published Y6 lens counts enable custom tomography."""
    original = load_sample("y6", "lens")

    result = build_survey_tomography(
        "des",
        year="y6",
        role="lens",
        overrides={
            "kind": "deterministic",
            "normalize_bins": False,
            "bins": {"scheme": "equal_number", "n_bins": 5},
        },
    )

    assert result.n_bins == 5
    np.testing.assert_allclose(result.nz, original.nz)
    np.testing.assert_allclose(
        sum(result.bins.values()),
        result.nz,
        atol=1e-14,
    )


@pytest.mark.parametrize("year,role,n_bins,n_z", SAMPLES)
def test_des_observational_footprint(year, role, n_bins, n_z):
    """Tests that DES presets provide consistent survey areas and sky fractions."""
    result = load_sample(year, role)
    properties = result.spec["sample_properties"]

    area = properties["survey_area_deg2"]
    assert area > 0.0
    assert properties["f_sky"] == pytest.approx(area / (4.0 * np.pi * (180.0 / np.pi) ** 2))
    assert properties["analysis_footprint"]["survey_area_deg2"] == area
