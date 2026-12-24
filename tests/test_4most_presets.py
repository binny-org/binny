"""Tests for analytical 4MOST CRS survey presets."""

import numpy as np
import pytest

from binny.surveys import (
    build_survey_tomography,
    load_survey_config,
    survey_population_stats,
)


def test_4most_config():
    cfg = load_survey_config("4most")
    assert len(cfg["tomography"]) == 10


@pytest.mark.parametrize(
    "scenario,sample,n_bins",
    [
        ("target", "crs_bg_r16.25_17.25", 1),
        ("target", "crs_bg_r17.25_17.75", 1),
        ("target", "crs_bg_r17.75_18.25", 1),
        ("target", "crs_bg_r18.25_18.75", 1),
        ("target", "crs_bg_r18.75_19.25", 1),
        ("target", "crs_bg", 1),
        ("forecast", "crs_bg", 3),
        ("target", "crs_lrg", 1),
        ("forecast", "crs_lrg", 3),
        ("photometric", "crs_lrg", 6),
    ],
)
def test_4most_tomography(scenario, sample, n_bins):
    if sample == "crs_lrg":
        pytest.importorskip("pyccl")

    tomo = build_survey_tomography(
        "4most",
        role="lens",
        scenario=scenario,
        sample=sample,
    )

    assert tomo.n_bins == n_bins

    np.testing.assert_allclose(np.trapezoid(tomo.nz, tomo.z), 1.0)

    for nz in tomo.bins.values():
        assert np.all(np.isfinite(nz))
        assert np.all(nz >= 0.0)
        np.testing.assert_allclose(np.trapezoid(nz, tomo.z), 1.0)


@pytest.mark.parametrize(
    "scenario,density",
    [
        ("target", 400.0),
        ("forecast", 268.0),
        ("photometric", 400.0),
    ],
)
def test_4most_lrg_density(scenario, density):
    pytest.importorskip("pyccl")

    tomo = build_survey_tomography(
        "4most",
        role="lens",
        scenario=scenario,
        sample="crs_lrg",
        include_tomo_metadata=True,
    )

    stats = survey_population_stats(tomo)

    np.testing.assert_allclose(
        sum(stats["angular_density_per_bin"].values()),
        density / 3600.0,
    )
