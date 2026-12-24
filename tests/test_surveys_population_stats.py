"""Tests for survey population statistics."""

import pytest

from binny.surveys import (
    build_survey_tomography,
    survey_population_stats,
)


@pytest.mark.parametrize("sample", ["lrg_sgc", "elg_sgc"])
def test_constant_comoving_density(sample: str) -> None:
    """Tests that explicitly supplied constant comoving densities are preserved."""
    tomo = build_survey_tomography(
        "desi",
        sample=sample,
        overrides={
            "sample_properties": {
                "number_density": {
                    "n_gal_comoving_h3_mpc3": 5e-4,
                },
            },
        },
        include_tomo_metadata=True,
    )

    stats = survey_population_stats(tomo)

    assert stats["comoving_density_per_bin"] == {i: 5e-4 for i in tomo.bins}


def test_constant_density_with_overridden_bins() -> None:
    """Tests that constant comoving density supports alternative binning."""
    tomo = build_survey_tomography(
        "desi",
        sample="lrg_sgc",
        overrides={
            "bins": {"edges": [0.4, 0.6, 0.8, 1.0]},
            "sample_properties": {
                "number_density": {
                    "n_gal_comoving_h3_mpc3": 5e-4,
                },
            },
        },
        include_tomo_metadata=True,
    )

    stats = survey_population_stats(tomo)

    assert stats["comoving_density_per_bin"] == {
        0: 5e-4,
        1: 5e-4,
        2: 5e-4,
    }


def test_lsst_angular_density() -> None:
    """Tests that LSST angular density is allocated across source bins."""
    tomo = build_survey_tomography(
        "lsst",
        role="source",
        year="1",
        include_tomo_metadata=True,
    )

    stats = survey_population_stats(tomo, fraction_mode="selected")

    total = tomo.spec["sample_properties"]["number_density"]["n_gal_arcmin2"]

    assert stats["angular_density_total"] == total
    assert sum(stats["angular_density_per_bin"].values()) == pytest.approx(total)


def test_lsst_absolute_population_density() -> None:
    """Tests that parent normalization preserves selection losses."""
    tomo = build_survey_tomography(
        "lsst",
        role="source",
        year="1",
        include_tomo_metadata=True,
    )

    stats = survey_population_stats(tomo, fraction_mode="parent")

    fractions = tomo.metadata["bins"]["frac_per_bin"]
    total = stats["angular_density_total"]

    assert stats["fractions"] == pytest.approx(fractions)
    assert stats["angular_density_per_bin"] == pytest.approx(
        {i: total * fraction for i, fraction in fractions.items()}
    )


def test_euclid_source_angular_density() -> None:
    """Tests that Euclid source density is allocated across source bins."""
    tomo = build_survey_tomography(
        "euclid",
        year="nominal",
        role="source",
        include_tomo_metadata=True,
    )

    stats = survey_population_stats(tomo, fraction_mode="selected")

    assert stats["angular_density_total"] == 30.0
    assert sum(stats["angular_density_per_bin"].values()) == pytest.approx(30.0)


def test_survey_population_stats_counts() -> None:
    """Tests that survey area determines angular population counts."""
    tomo = build_survey_tomography(
        "euclid",
        year="nominal",
        role="source",
        include_tomo_metadata=True,
    )

    stats = survey_population_stats(tomo, fraction_mode="selected", survey_area_arcmin2=100.0)

    assert sum(stats["angular_count_per_bin"].values()) == pytest.approx(3000.0)


def test_survey_population_stats_requires_metadata() -> None:
    """Tests that population statistics require tomography metadata."""
    tomo = build_survey_tomography("desi", sample="lrg_sgc")

    with pytest.raises(ValueError):
        survey_population_stats(tomo)


def test_euclid_per_bin_density() -> None:
    """Tests that Euclid published per-bin densities are preserved."""
    tomo = build_survey_tomography(
        "euclid",
        year="nominal",
        role="lens",
        include_tomo_metadata=True,
    )

    stats = survey_population_stats(tomo)

    assert stats["comoving_density_per_bin"] == {
        0: 6.86e-4,
        1: 5.58e-4,
        2: 4.21e-4,
        3: 2.61e-4,
    }


def test_euclid_density_rejects_changed_bin_edges() -> None:
    """Tests that published densities cannot be assigned to different intervals."""
    tomo = build_survey_tomography(
        "euclid",
        year="nominal",
        role="lens",
        overrides={
            "bins": {"edges": [0.9, 1.05, 1.25, 1.55, 1.8]},
        },
        include_tomo_metadata=True,
    )

    with pytest.raises(ValueError, match="reference edges"):
        survey_population_stats(tomo)


def test_euclid_density_preserves_absolute_fractions() -> None:
    """Tests that comoving densities are independent of fraction normalization."""
    tomo = build_survey_tomography(
        "euclid",
        year="nominal",
        role="lens",
        include_tomo_metadata=True,
    )

    normalized = survey_population_stats(tomo, fraction_mode="selected")
    absolute = survey_population_stats(tomo, fraction_mode="parent")

    assert normalized["comoving_density_per_bin"] == absolute["comoving_density_per_bin"]

    assert sum(normalized["fractions"].values()) == pytest.approx(1.0)
    assert sum(absolute["fractions"].values()) < 1.0


@pytest.mark.parametrize(
    "sample, expected_count, expected_volume",
    [
        ("bgs_any_sgc", 2821862.593123555, 495998173.16500086),
        ("lrg_sgc", 956042.6773259187, 2430907460.650882),
    ],
)
def test_desi_tabulated_population(
    sample: str,
    expected_count: float,
    expected_volume: float,
) -> None:
    """Tests that tabulated populations conserve counts and volumes."""
    tomo = build_survey_tomography(
        "desi",
        sample=sample,
        include_tomo_metadata=True,
    )

    stats = survey_population_stats(tomo)

    counts = stats["total_count_per_bin"]
    volumes = stats["volume_per_bin"]
    densities = stats["comoving_density_per_bin"]

    assert sum(counts.values()) == pytest.approx(expected_count, rel=1e-12)
    assert sum(volumes.values()) == pytest.approx(expected_volume, rel=1e-12)

    for i in tomo.bins:
        assert densities[i] == pytest.approx(counts[i] / volumes[i])


def test_desi_tabulated_population_rebinning() -> None:
    """Tests that aligned rebinning conserves counts and volumes."""
    original = build_survey_tomography(
        "desi",
        sample="lrg_sgc",
        include_tomo_metadata=True,
    )

    rebinned = build_survey_tomography(
        "desi",
        sample="lrg_sgc",
        overrides={"bins": {"edges": [0.4, 0.6, 0.8, 1.1]}},
        include_tomo_metadata=True,
    )

    original_stats = survey_population_stats(original)
    rebinned_stats = survey_population_stats(rebinned)

    for key in ("total_count_per_bin", "volume_per_bin"):
        assert sum(rebinned_stats[key].values()) == pytest.approx(
            sum(original_stats[key].values()),
            rel=1e-12,
        )


def test_desi_tabulated_population_rejects_unaligned_edges() -> None:
    """Tests that unsupported partial native intervals are rejected."""
    tomo = build_survey_tomography(
        "desi",
        sample="lrg_sgc",
        overrides={"bins": {"edges": [0.4, 0.755, 1.1]}},
        include_tomo_metadata=True,
    )

    with pytest.raises(ValueError, match="does not align"):
        survey_population_stats(tomo)


def test_desi_tabulated_population_merging() -> None:
    """Tests that merged densities are weighted by comoving volume."""
    original = build_survey_tomography(
        "desi",
        sample="lrg_sgc",
        overrides={"bins": {"edges": [0.4, 0.75, 1.1]}},
        include_tomo_metadata=True,
    )

    merged = build_survey_tomography(
        "desi",
        sample="lrg_sgc",
        overrides={"bins": {"edges": [0.4, 1.1]}},
        include_tomo_metadata=True,
    )

    original_stats = survey_population_stats(original)
    merged_stats = survey_population_stats(merged)

    expected = sum(original_stats["total_count_per_bin"].values()) / sum(
        original_stats["volume_per_bin"].values()
    )

    assert merged_stats["comoving_density_per_bin"][0] == pytest.approx(expected)


@pytest.mark.parametrize("index", [-1, 100, None, 1.5, True])
def test_desi_tabulated_population_rejects_invalid_columns(index) -> None:
    """Tests that invalid population column indices are rejected."""
    tomo = build_survey_tomography(
        "desi",
        sample="lrg_sgc",
        include_tomo_metadata=True,
    )

    density = tomo.spec["sample_properties"]["number_density"]
    density["n_gal_comoving_h3_mpc3_col"] = index

    with pytest.raises(ValueError, match="Invalid tabulated population column"):
        survey_population_stats(tomo)


def test_desi_tabulated_population_rejects_inconsistent_density() -> None:
    """Tests that tabulated densities agree with counts divided by volume."""
    tomo = build_survey_tomography(
        "desi",
        sample="lrg_sgc",
        include_tomo_metadata=True,
    )

    density = tomo.spec["sample_properties"]["number_density"]
    density["n_gal_comoving_h3_mpc3_col"] = density["total_count_col"]

    with pytest.raises(ValueError, match="disagree with counts divided by volume"):
        survey_population_stats(tomo)


def test_lsst_dp2_uses_parent_density_convention() -> None:
    """Tests that DP2 uses its catalogue parent density by default."""
    tomo = build_survey_tomography(
        "lsst",
        role="source",
        sample="dp2_r24p5",
        include_tomo_metadata=True,
    )

    stats = survey_population_stats(tomo)
    fractions = tomo.metadata["bins"]["frac_per_bin"]

    assert stats["fraction_mode"] == "parent"
    assert stats["angular_density_total"] == pytest.approx(21.466907)
    assert stats["fractions"] == pytest.approx(fractions)
    assert stats["angular_density_per_bin"] == pytest.approx(
        {i: 21.466907 * fraction for i, fraction in fractions.items()}
    )


def test_lsst_dp2_catalogue_density_consistency() -> None:
    """Tests that DP2 density agrees with catalogue counts and area."""
    tomo = build_survey_tomography(
        "lsst",
        role="source",
        sample="dp2_r24p5",
        include_tomo_metadata=True,
    )

    properties = tomo.spec["sample_properties"]
    count = properties["counts"]["n_final"]
    area = properties["footprint"]["survey_area"] * 3600.0
    density = properties["number_density"]["n_gal_arcmin2"]

    assert density == pytest.approx(count / area, rel=1e-6)


@pytest.mark.parametrize(
    "uncertainties",
    [
        {"completeness": 0.5},
        {"catastrophic_frac": 0.1},
        {"specz_scatter": 0.01},
    ],
)
def test_tabulated_population_rejects_modified_selection(
    uncertainties,
) -> None:
    """Tests that tabulated populations reject modified selections."""
    tomo = build_survey_tomography(
        "desi",
        sample="lrg_sgc",
        overrides={"uncertainties": uncertainties},
        include_tomo_metadata=True,
    )

    with pytest.raises(ValueError, match="unmodified spectroscopic selection"):
        survey_population_stats(tomo)


@pytest.mark.parametrize("role", ["source", "lens"])
@pytest.mark.parametrize("fraction_mode", [None, "parent", "selected"])
def test_euclid_dr3_like_angular_density(role, fraction_mode):
    """Tests that CLOE published angular densities are recovered."""
    tomo = build_survey_tomography(
        "euclid",
        year="dr3_like",
        role=role,
        include_tomo_metadata=True,
    )

    density = tomo.spec["sample_properties"]["number_density"]
    stats = survey_population_stats(tomo, fraction_mode=fraction_mode)

    assert stats["fraction_mode"] == (fraction_mode or "parent")
    assert stats["angular_density_total"] == pytest.approx(density["total"])
    assert stats["angular_density_per_bin"] == pytest.approx(
        dict(enumerate(density["per_bin"])),
        rel=1e-12,
    )
